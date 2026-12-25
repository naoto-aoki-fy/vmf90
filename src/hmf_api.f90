! Public C bindings for the HMF solver.
module hmf_api
  use, intrinsic :: iso_c_binding
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use Vlasov_module, only: advance_x, advance_v, compute_rho, compute_phi, get_x, get_v
  use HMF_module, only: HMF, newHMF, compute_M, compute_force, compute_phys, compute_moments, compute_edf
  implicit none
  private

  ! These values mirror include/hmf.h.
  integer(c_int), parameter :: ok = 0, invalid_argument = 1, allocation_failed = 2
  integer(c_int), parameter :: uninitialized = 3, disabled = 4, invalid_distribution = 5, numeric_error = 6
  integer(c_int), parameter :: standard = 0, external = 1
  integer(c_int), parameter :: norm_none = 0, norm_auto = 1, norm_check = 2
  double precision, parameter :: mass_tolerance = 1.d-10

  type :: simulation
     type(HMF) :: model
     integer :: n_steps, n_pmoments, n_hmoments
     real(c_double) :: time = 0.d0
     logical :: initialized = .false.
     real(c_double), allocatable :: backup(:,:)
  end type simulation

  type, bind(C) :: observables
     real(c_double) :: time, mass, energy, momentum, mx, my, i2, i3, en_int, en_kin
  end type observables

  character(kind=c_char, len=80), target, save :: messages(0:7) = &
       [character(kind=c_char, len=80) :: &
       'success'//c_null_char, &
       'invalid argument or buffer size'//c_null_char, &
       'memory allocation failed'//c_null_char, &
       'set the distribution before evolving it or retrieving results'//c_null_char, &
       'requested diagnostic was disabled at creation'//c_null_char, &
       'invalid distribution values or mass'//c_null_char, &
       'computation produced a non-finite result'//c_null_char, &
       'unknown HMF status'//c_null_char]

contains

  integer(c_int) function hmf_create(out, nx, nv, vmax, dt, n_steps, model, epsilon, hfield, &
       n_pmoments, n_hmoments, edf_bins) bind(C)
    type(c_ptr), value :: out
    integer(c_int), value :: nx, nv, n_steps, model, n_pmoments, n_hmoments, edf_bins
    real(c_double), value :: vmax, dt, epsilon, hfield
    type(c_ptr), pointer :: handle
    type(simulation), pointer :: state
    integer :: status
    integer(c_size_t) :: max_reals

    hmf_create = invalid_argument
    if (.not. c_associated(out)) return
    call c_f_pointer(out, handle)
    if (c_associated(handle)) return

    if (nx < 2 .or. nx == huge(nx) .or. nv < 2 .or. nv == huge(nv) .or. n_steps < 1) return
    if (n_pmoments == huge(n_pmoments) .or. n_hmoments == huge(n_hmoments)) return
    if (n_pmoments < 0 .or. n_hmoments < 0 .or. edf_bins < 0 .or. edf_bins == 1 .or. edf_bins == huge(edf_bins)) return
    if (.not. all(ieee_is_finite([vmax, dt, epsilon, hfield]))) return
    if (vmax <= 0.d0 .or. vmax > sqrt(huge(vmax)) .or. dt <= 0.d0) return
    if ((2.d0*vmax/dble(nv-1))/6.d0 <= 0.d0 .or. .not. ieee_is_finite(dt*vmax)) return
    select case (model)
    case (standard)
       if (epsilon /= 1.d0 .or. hfield /= 0.d0) return
    case (external)
    case default
       return
    end select

    hmf_create = allocation_failed
    ! Ensure that the byte size of the grid is representable before allocating.
    max_reals = huge(max_reals)/c_sizeof(vmax)
    if (int(nx+1,c_size_t) > max_reals/nv) return
    allocate(state, stat=status)
    if (status /= 0) return
    call newHMF(state%model, nx, nv, vmax, dt, model == external, epsilon, hfield, edf_bins, status)
    if (status == 0) allocate(state%backup(nx,nv), stat=status)
    if (status /= 0) then
       deallocate(state)
       return
    end if

    state%n_steps = n_steps
    state%n_pmoments = n_pmoments
    state%n_hmoments = n_hmoments
    handle = c_loc(state)
    hmf_create = ok
  end function hmf_create

  integer(c_int) function hmf_destroy(handle_ptr) bind(C)
    type(c_ptr), value :: handle_ptr
    type(c_ptr), pointer :: handle
    type(simulation), pointer :: state

    hmf_destroy = invalid_argument
    if (.not. c_associated(handle_ptr)) return
    call c_f_pointer(handle_ptr, handle)
    if (c_associated(handle)) then
       call c_f_pointer(handle, state)
       deallocate(state)
       handle = c_null_ptr
    end if
    hmf_destroy = ok
  end function hmf_destroy

  integer(c_int) function get_state(handle, state, require_distribution) result(status)
    type(c_ptr), intent(in) :: handle
    type(simulation), pointer, intent(out) :: state
    logical, intent(in) :: require_distribution

    status = invalid_argument
    if (.not. c_associated(handle)) return
    call c_f_pointer(handle, state)
    if (require_distribution .and. .not. state%initialized) then
       status = uninitialized
    else
       status = ok
    end if
  end function get_state

  integer(c_int) function output_vector(address, count, expected, values) result(status)
    type(c_ptr), intent(in) :: address
    integer(c_size_t), intent(in) :: count
    integer, intent(in) :: expected
    real(c_double), pointer, contiguous, intent(out) :: values(:)

    status = invalid_argument
    if (count /= int(expected,c_size_t) .or. .not. c_associated(address)) return
    call c_f_pointer(address, values, [expected])
    status = ok
  end function output_vector

  ! Separate input and output dummies avoid a temporary for potentially aliased
  ! array expressions. All callers pass distinct storage.
  subroutine copy_distribution(source, destination)
    real(c_double), intent(in) :: source(:,:)
    real(c_double), intent(out) :: destination(:,:)

    destination(:,:) = source
  end subroutine copy_distribution

  integer(c_int) function hmf_set_f(handle, input, nx, nv, normalization, allow_negative) bind(C)
    type(c_ptr), value :: handle, input
    integer(c_int), value :: nx, nv, normalization, allow_negative
    type(simulation), pointer :: state
    real(c_double), pointer, contiguous :: f(:,:)
    real(c_double) :: mass
    integer :: i, j

    hmf_set_f = get_state(handle, state, .false.)
    if (hmf_set_f /= ok) return
    hmf_set_f = invalid_argument
    if (.not. c_associated(input) .or. nx /= state%model%V%Nx .or. nv /= state%model%V%Nv) return
    if (normalization /= norm_none .and. normalization /= norm_auto .and. normalization /= norm_check) return
    if (allow_negative /= 0 .and. allow_negative /= 1) return
    call c_f_pointer(input, f, [nx,nv])

    hmf_set_f = invalid_distribution
    if (.not. all(ieee_is_finite(f))) return
    if (allow_negative == 0) then
       if (any(f < 0.d0)) return
    end if
    associate(v => state%model%V)
       mass = sum(f)*v%dx*v%dv
       if (.not. ieee_is_finite(mass) .or. mass <= 0.d0) return
       select case (normalization)
       case (norm_auto)
          do concurrent (i=1:nx, j=1:nv)
             state%backup(i,j) = f(i,j)/mass
          end do
          if (.not. all(ieee_is_finite(state%backup))) return
          mass = sum(state%backup)*v%dx*v%dv
          if (.not. ieee_is_finite(mass) .or. mass <= 0.d0) return
          call copy_distribution(state%backup, v%f(1:nx,:))
       case (norm_check)
          if (abs(mass-1.d0) > mass_tolerance) return
          call copy_distribution(f, v%f(1:nx,:))
       case (norm_none)
          call copy_distribution(f, v%f(1:nx,:))
       end select
       v%f(nx+1,:) = v%f(1,:)
    end associate
    state%initialized = .true.
    state%time = 0.d0
    hmf_set_f = ok
  end function hmf_set_f

  integer(c_int) function hmf_advance(handle) bind(C)
    type(c_ptr), value :: handle
    type(simulation), pointer :: state
    real(c_double) :: time, drift
    integer :: step

    hmf_advance = get_state(handle, state, .true.)
    if (hmf_advance /= ok) return

    associate(v => state%model%V)
       call copy_distribution(v%f(1:v%Nx,:), state%backup)
       time = state%time
       call advance_x(v, 0.5d0)
       do step=0,state%n_steps-1
          call compute_rho(v)
          call compute_force(state%model)
          if (.not. all(ieee_is_finite(v%force))) exit
          call advance_v(v, 1.d0)
          drift = 1.d0
          if (step == state%n_steps-1) drift = 0.5d0
          call advance_x(v, drift)
          time = time + v%DT
       end do

       if (step < state%n_steps .or. .not. ieee_is_finite(time) .or. &
            .not. all(ieee_is_finite(v%f(1:v%Nx,:)))) then
          call copy_distribution(state%backup, v%f(1:v%Nx,:))
          hmf_advance = numeric_error
       else
          state%time = time
       end if
       v%f(v%Nx+1,:) = v%f(1,:)
    end associate
  end function hmf_advance

  integer(c_int) function hmf_get_time(handle, out) bind(C)
    type(c_ptr), value :: handle, out
    type(simulation), pointer :: state
    real(c_double), pointer :: time

    hmf_get_time = get_state(handle, state, .false.)
    if (hmf_get_time /= ok) return
    if (.not. c_associated(out)) then
       hmf_get_time = invalid_argument
       return
    end if
    call c_f_pointer(out, time)
    time = state%time
  end function hmf_get_time

  integer(c_int) function hmf_get_grid(handle, theta_ptr, nx, p_ptr, nv) bind(C)
    type(c_ptr), value :: handle, theta_ptr, p_ptr
    integer(c_size_t), value :: nx, nv
    type(simulation), pointer :: state
    real(c_double), pointer, contiguous :: theta(:), p(:)
    integer :: i

    hmf_get_grid = get_state(handle, state, .false.)
    if (hmf_get_grid /= ok) return
    hmf_get_grid = output_vector(theta_ptr, nx, state%model%V%Nx, theta)
    if (hmf_get_grid /= ok) return
    hmf_get_grid = output_vector(p_ptr, nv, state%model%V%Nv, p)
    if (hmf_get_grid /= ok) return
    do i=1,state%model%V%Nx
       theta(i) = get_x(state%model%V,i)
    end do
    do i=1,state%model%V%Nv
       p(i) = get_v(state%model%V,i)
    end do
  end function hmf_get_grid

  integer(c_int) function hmf_get_f(handle, out, nx, nv) bind(C)
    type(c_ptr), value :: handle, out
    integer(c_int), value :: nx, nv
    type(simulation), pointer :: state
    real(c_double), pointer, contiguous :: f(:,:)

    hmf_get_f = get_state(handle, state, .true.)
    if (hmf_get_f /= ok) return
    if (.not. c_associated(out) .or. nx /= state%model%V%Nx .or. nv /= state%model%V%Nv) then
       hmf_get_f = invalid_argument
       return
    end if
    call c_f_pointer(out, f, [nx,nv])
    call copy_distribution(state%model%V%f(1:nx,:), f)
  end function hmf_get_f

  integer(c_int) function hmf_get_rho(handle, out, nx) bind(C)
    type(c_ptr), value :: handle, out
    integer(c_size_t), value :: nx
    type(simulation), pointer :: state
    real(c_double), pointer, contiguous :: rho(:)
    integer :: i

    hmf_get_rho = get_state(handle, state, .true.)
    if (hmf_get_rho /= ok) return
    hmf_get_rho = output_vector(out, nx, state%model%V%Nx, rho)
    if (hmf_get_rho /= ok) return
    call compute_rho(state%model%V)
    do i=1,state%model%V%Nx
       rho(i) = state%model%V%rho(i)
    end do
  end function hmf_get_rho

  integer(c_int) function hmf_get_phi(handle, out, nv) bind(C)
    type(c_ptr), value :: handle, out
    integer(c_size_t), value :: nv
    type(simulation), pointer :: state
    real(c_double), pointer, contiguous :: phi(:)
    integer :: i

    hmf_get_phi = get_state(handle, state, .true.)
    if (hmf_get_phi /= ok) return
    hmf_get_phi = output_vector(out, nv, state%model%V%Nv, phi)
    if (hmf_get_phi /= ok) return
    call compute_phi(state%model%V)
    do i=1,state%model%V%Nv
       phi(i) = state%model%V%phi(i)
    end do
  end function hmf_get_phi

  subroutine update_magnetization(model)
    type(HMF), intent(inout) :: model

    call compute_rho(model%V)
    call compute_M(model)
  end subroutine update_magnetization

  integer(c_int) function hmf_get_magnetization(handle, out) bind(C)
    type(c_ptr), value :: handle, out
    type(simulation), pointer :: state
    real(c_double), pointer, contiguous :: mx_my(:)

    hmf_get_magnetization = get_state(handle, state, .true.)
    if (hmf_get_magnetization /= ok) return
    hmf_get_magnetization = output_vector(out, 2_c_size_t, 2, mx_my)
    if (hmf_get_magnetization /= ok) return
    call update_magnetization(state%model)
    mx_my = [state%model%Mx, state%model%My]
  end function hmf_get_magnetization

  integer(c_int) function hmf_get_observables(handle, out) bind(C)
    type(c_ptr), value :: handle, out
    type(simulation), pointer :: state
    type(observables), pointer :: values

    hmf_get_observables = get_state(handle, state, .true.)
    if (hmf_get_observables /= ok) return
    if (.not. c_associated(out)) then
       hmf_get_observables = invalid_argument
       return
    end if
    call c_f_pointer(out, values)
    call update_magnetization(state%model)
    call compute_phys(state%model)
    associate(m => state%model)
       values = observables(state%time, m%V%masse, m%V%energie, m%V%momentum, m%Mx, m%My, &
            m%I2, m%I3, m%V%en_int, m%V%en_kin)
    end associate
  end function hmf_get_observables

  integer(c_int) function hmf_get_pn(handle, out, n) bind(C)
    type(c_ptr), value :: handle, out
    integer(c_size_t), value :: n
    hmf_get_pn = get_moments(handle, out, n, .false.)
  end function hmf_get_pn

  integer(c_int) function hmf_get_hn(handle, out, n) bind(C)
    type(c_ptr), value :: handle, out
    integer(c_size_t), value :: n
    hmf_get_hn = get_moments(handle, out, n, .true.)
  end function hmf_get_hn

  integer(c_int) function get_moments(handle, out, n, energy_moments) result(status)
    type(c_ptr), intent(in) :: handle, out
    integer(c_size_t), intent(in) :: n
    logical, intent(in) :: energy_moments
    type(simulation), pointer :: state
    real(c_double), pointer, contiguous :: moments(:)
    integer :: count

    status = get_state(handle, state, .true.)
    if (status /= ok) return
    count = state%n_pmoments
    if (energy_moments) count = state%n_hmoments
    if (count == 0) then
       status = disabled
       return
    end if

    status = output_vector(out, n, count, moments)
    if (status /= ok) return
    if (energy_moments) call update_magnetization(state%model)
    call compute_moments(state%model, moments, energy_moments)
  end function get_moments

  integer(c_int) function hmf_get_edf(handle, edges_ptr, values_ptr, n_bins) bind(C)
    type(c_ptr), value :: handle, edges_ptr, values_ptr
    integer(c_size_t), value :: n_bins
    type(simulation), pointer :: state
    real(c_double), pointer, contiguous :: edges(:), values(:)
    integer :: n, i
    logical :: computed

    hmf_get_edf = get_state(handle, state, .true.)
    if (hmf_get_edf /= ok) return
    associate(m => state%model)
       if (.not. allocated(m%edf)) then
          hmf_get_edf = disabled
          return
       end if

       n = size(m%edf)
       hmf_get_edf = output_vector(values_ptr, n_bins, n, values)
       if (hmf_get_edf /= ok) return
       if (.not. c_associated(edges_ptr)) then
          hmf_get_edf = invalid_argument
          return
       end if
       call c_f_pointer(edges_ptr, edges, [n+1])
       call update_magnetization(m)
       call compute_edf(m, computed)
       if (.not. computed) then
          hmf_get_edf = numeric_error
          return
       end if

       do i=1,n
          edges(i) = m%e_min + (i-1)*m%de
       end do
       edges(n+1) = m%e_max
       values = m%edf
    end associate
  end function hmf_get_edf

  type(c_ptr) function hmf_strerror(status) bind(C)
    integer(c_int), value :: status
    integer :: i

    i = 7
    if (status >= ok .and. status <= numeric_error) i = status
    hmf_strerror = c_loc(messages(i)(1:1))
  end function hmf_strerror

end module hmf_api
