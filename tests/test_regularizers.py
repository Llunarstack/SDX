"""Opt-in training regularizers: dispersive loss (Wang & He 2025) and contrastive flow matching (Stoica et al. 2025)."""

import torch


def _train_cfg(*argv: str):
    from training.cli import build_train_arg_parser, build_train_config_from_args

    return build_train_config_from_args(build_train_arg_parser().parse_args(list(argv)))


def test_dispersive_loss_is_flat_when_collapsed_and_pushes_spread_batches():
    from utils.training.objectives import dispersive_loss

    collapsed = torch.ones(8, 32).mul(3.0).requires_grad_()
    loss_c = dispersive_loss(collapsed)
    loss_c.backward()
    assert abs(loss_c.item()) < 1e-6 and float(collapsed.grad.abs().max()) < 1e-6

    torch.manual_seed(0)
    spread = (torch.randn(8, 32) * 0.5).requires_grad_()
    loss_s = dispersive_loss(spread)
    loss_s.backward()
    assert loss_s.item() < loss_c.item() and float(spread.grad.norm()) > 1e-3
    assert torch.isfinite(dispersive_loss(torch.randn(8, 4, 16) * 1e4))  # logsumexp: no overflow on huge inputs
    assert float(dispersive_loss(torch.randn(1, 16))) == 0.0


def test_contrastive_fm_changes_only_flow_loss_and_is_off_at_zero():
    from diffusion import create_diffusion
    from training.loop import diffusion_step_loss

    model = torch.nn.Conv2d(4, 4, 1)  # stand-in DiT: model(x_t, t) -> velocity
    fwd = model.forward
    model.forward = lambda x, t, **kw: fwd(x)
    d = create_diffusion(num_timesteps=1000)
    lat, noise = torch.randn(4, 4, 8, 8), torch.randn(4, 4, 8, 8)
    t = torch.randint(0, 1000, (4,))

    def loss(*flags):
        cfg = _train_cfg("--data-path", "x", *flags)
        torch.manual_seed(0)
        return float(
            diffusion_step_loss(cfg, d, model, lat, t, {}, None, noise, refinement_prob=0.0, refinement_max_t=0)
        )

    flow = ("--flow-matching-training",)
    assert loss(*flow, "--contrastive-fm-weight", "0") == loss(*flow)
    assert loss(*flow, "--contrastive-fm-weight", "0.05") < loss(*flow)  # subtracts a positive term
    assert loss("--contrastive-fm-weight", "0.05") == loss()  # VP mode ignores it

    from utils.training.monitoring import validate_train_config

    issues = validate_train_config(
        _train_cfg("--data-path", ".", "--contrastive-fm-weight", "0.05"), require_cuda=False
    )
    assert any("contrastive_fm_weight only applies" in i for i in issues)


def test_three_step_smoke_with_both_regularizers_and_repa_head():
    from config.train_config import get_dit_build_kwargs
    from diffusion import create_diffusion
    from models.dit_text import DiT_Text
    from training.loop import conditioning_kwargs, diffusion_step_loss, step_timesteps, training_noise
    from utils.training.objectives import DispersiveCapture, dispersive_loss

    torch.manual_seed(0)
    cfg = _train_cfg(
        "--data-path", "x", "--image-size", "64", "--flow-matching-training", "--contrastive-fm-weight", "0.05",
        "--dispersive-weight", "0.5", "--repa-weight", "0.5", "--repa-out-dim", "16",
    )  # fmt: skip
    kw = {**get_dit_build_kwargs(cfg, class_dropout_prob=0.0), "text_dim": 32}
    model = DiT_Text(**kw, depth=4, hidden_size=64, num_heads=2, patch_size=2)
    cap = DispersiveCapture(model, cfg.dispersive_block)
    assert cap.block_index == 1  # depth // 4
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    d = create_diffusion(num_timesteps=1000)
    lat, enc = torch.randn(4, 4, 8, 8), torch.randn(4, 7, 32)
    for step in range(3):
        mk = conditioning_kwargs(
            cfg, {}, lat, "cpu", encoder_hidden=enc, encoder_hidden_neg=None, style_embedding=None, token_weights=None
        )
        t = step_timesteps(cfg, 1000, 4, torch.device("cpu"), global_step=step)
        loss = diffusion_step_loss(
            cfg, d, model, lat, t, mk, None, training_noise(cfg, lat), refinement_prob=0.0, refinement_max_t=0
        )
        z = cap.pop()
        assert z is not None and z.shape == (4, 64) and cap.pop() is None
        repa = model._repa_projected  # REPA head still fills on the same forward
        loss = loss + cfg.dispersive_weight * dispersive_loss(z, cfg.dispersive_tau) + 0.5 * repa.pow(2).mean()
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    cap.remove()
    assert not model.blocks[1]._forward_hooks
