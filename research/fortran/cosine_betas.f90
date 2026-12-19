! Optional research schedule. Prints IDDPM cosine betas, one per line.
! python -m scripts.tools fortran_schedule compares this with diffusion.schedules.

program cosine_betas
  implicit none
  integer :: n, i, argc
  real(8) :: s, abar0, abar, prev, beta, t, max_beta
  character(len=32) :: arg
  s = 0.008d0
  max_beta = 0.999d0
  n = 1000
  argc = command_argument_count()
  if (argc >= 1) then
    call get_command_argument(1, arg)
    read(arg, *) n
  end if
  abar0 = f(0.0d0)
  prev = 1.0d0
  do i = 1, n
    t = dble(i) / dble(n)
    abar = f(t) / abar0
    beta = min(max_beta, 1.0d0 - abar / prev)
    print *, beta
    prev = abar
  end do
contains
  real(8) function f(t)
    real(8), intent(in) :: t
    real(8), parameter :: pi = 3.141592653589793d0
    f = cos((t + s) / (1.0d0 + s) * pi / 2.0d0)**2
  end function f
end program cosine_betas
