/* Windows HLSL alpha-over via D3D11 compute. Host buffers in/out; Python falls back to NumPy. */
#ifndef SDX_BUILD
#define SDX_BUILD
#endif
#include "sdx.h"

#ifdef _WIN32
#include <d3d11.h>
#include <d3dcompiler.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <windows.h>

#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "d3dcompiler.lib")

static const char *kShader =
    "RWStructuredBuffer<float> Fg : register(u0);\n"
    "RWStructuredBuffer<float> Bg : register(u1);\n"
    "RWStructuredBuffer<float> Out : register(u2);\n"
    "cbuffer Params : register(b0) { uint Width; uint Height; };\n"
    "[numthreads(8, 8, 1)]\n"
    "void main(uint3 id : SV_DispatchThreadID) {\n"
    "  if (id.x >= Width || id.y >= Height) return;\n"
    "  uint i = (id.y * Width + id.x) * 4;\n"
    "  float a = saturate(Fg[i + 3]);\n"
    "  Out[i] = Fg[i] * a + Bg[i] * (1.0 - a);\n"
    "  Out[i+1] = Fg[i+1] * a + Bg[i+1] * (1.0 - a);\n"
    "  Out[i+2] = Fg[i+2] * a + Bg[i+2] * (1.0 - a);\n"
    "  Out[i+3] = a + Bg[i+3] * (1.0 - a);\n"
    "}\n";

extern "C" SDX_API int sdx_hlsl_alpha_over_f32(const float *fg, const float *bg, float *out, int height, int width) {
    if (!fg || !bg || !out || height <= 0 || width <= 0) return -1;
    const UINT count = (UINT)height * (UINT)width * 4u;
    const UINT bytes = count * sizeof(float);

    ID3D11Device *device = nullptr;
    ID3D11DeviceContext *ctx = nullptr;
    D3D_FEATURE_LEVEL level;
    if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &device,
                                 &level, &ctx))) {
        return -2;
    }

    ID3DBlob *code = nullptr;
    ID3DBlob *errors = nullptr;
    HRESULT hr = D3DCompile(kShader, strlen(kShader), "alpha_over.hlsl", nullptr, nullptr, "main", "cs_5_0", 0, 0, &code,
                            &errors);
    if (FAILED(hr)) {
        if (errors) errors->Release();
        ctx->Release();
        device->Release();
        return -3;
    }
    if (errors) errors->Release();

    ID3D11ComputeShader *shader = nullptr;
    hr = device->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &shader);
    code->Release();
    if (FAILED(hr)) {
        ctx->Release();
        device->Release();
        return -4;
    }

    auto make_buf = [&](const float *src, UINT bind) -> ID3D11Buffer * {
        D3D11_BUFFER_DESC desc = {};
        desc.ByteWidth = bytes;
        desc.Usage = D3D11_USAGE_DEFAULT;
        desc.BindFlags = bind;
        desc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        desc.StructureByteStride = sizeof(float);
        D3D11_SUBRESOURCE_DATA init = {};
        init.pSysMem = src;
        ID3D11Buffer *buf = nullptr;
        if (FAILED(device->CreateBuffer(&desc, src ? &init : nullptr, &buf))) return nullptr;
        return buf;
    };

    ID3D11Buffer *fg_buf = make_buf(fg, D3D11_BIND_UNORDERED_ACCESS);
    ID3D11Buffer *bg_buf = make_buf(bg, D3D11_BIND_UNORDERED_ACCESS);
    ID3D11Buffer *out_buf = make_buf(nullptr, D3D11_BIND_UNORDERED_ACCESS);
    if (!fg_buf || !bg_buf || !out_buf) {
        if (fg_buf) fg_buf->Release();
        if (bg_buf) bg_buf->Release();
        if (out_buf) out_buf->Release();
        shader->Release();
        ctx->Release();
        device->Release();
        return -5;
    }

    auto make_uav = [&](ID3D11Buffer *buf) -> ID3D11UnorderedAccessView * {
        D3D11_UNORDERED_ACCESS_VIEW_DESC uav = {};
        uav.Format = DXGI_FORMAT_UNKNOWN;
        uav.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
        uav.Buffer.NumElements = count;
        ID3D11UnorderedAccessView *view = nullptr;
        if (FAILED(device->CreateUnorderedAccessView(buf, &uav, &view))) return nullptr;
        return view;
    };
    ID3D11UnorderedAccessView *uavs[3] = {make_uav(fg_buf), make_uav(bg_buf), make_uav(out_buf)};
    if (!uavs[0] || !uavs[1] || !uavs[2]) {
        for (auto *v : uavs)
            if (v) v->Release();
        fg_buf->Release();
        bg_buf->Release();
        out_buf->Release();
        shader->Release();
        ctx->Release();
        device->Release();
        return -6;
    }

    struct Params {
        UINT width;
        UINT height;
    } params = {(UINT)width, (UINT)height};
    D3D11_BUFFER_DESC cdesc = {};
    cdesc.ByteWidth = 16;
    cdesc.Usage = D3D11_USAGE_DEFAULT;
    cdesc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    D3D11_SUBRESOURCE_DATA cinit = {};
    cinit.pSysMem = &params;
    ID3D11Buffer *cbuf = nullptr;
    device->CreateBuffer(&cdesc, &cinit, &cbuf);

    ctx->CSSetShader(shader, nullptr, 0);
    ctx->CSSetUnorderedAccessViews(0, 3, uavs, nullptr);
    if (cbuf) ctx->CSSetConstantBuffers(0, 1, &cbuf);
    ctx->Dispatch((width + 7) / 8, (height + 7) / 8, 1);

    D3D11_BUFFER_DESC sdesc = {};
    sdesc.ByteWidth = bytes;
    sdesc.Usage = D3D11_USAGE_STAGING;
    sdesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    sdesc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
    sdesc.StructureByteStride = sizeof(float);
    ID3D11Buffer *staging = nullptr;
    int rc = -7;
    if (SUCCEEDED(device->CreateBuffer(&sdesc, nullptr, &staging))) {
        ctx->CopyResource(staging, out_buf);
        D3D11_MAPPED_SUBRESOURCE mapped = {};
        if (SUCCEEDED(ctx->Map(staging, 0, D3D11_MAP_READ, 0, &mapped))) {
            memcpy(out, mapped.pData, bytes);
            ctx->Unmap(staging, 0);
            rc = 0;
        }
        staging->Release();
    }

    if (cbuf) cbuf->Release();
    for (auto *v : uavs) v->Release();
    fg_buf->Release();
    bg_buf->Release();
    out_buf->Release();
    shader->Release();
    ctx->Release();
    device->Release();
    return rc;
}
#else
extern "C" int sdx_hlsl_alpha_over_f32(const float *, const float *, float *, int, int) { return -1; }
#endif
