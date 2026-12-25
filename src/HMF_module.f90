! Copyright (C) 2009-2011 Pierre de Buyl

! This file is part of vmf90

! vmf90 is free software: you can redistribute it and/or modify
! it under the terms of the GNU General Public License as published by
! the Free Software Foundation, either version 3 of the License, or
! (at your option) any later version.

! vmf90 is distributed in the hope that it will be useful,
! but WITHOUT ANY WARRANTY; without even the implied warranty of
! MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
! GNU General Public License for more details.

! You should have received a copy of the GNU General Public License
! along with vmf90.  If not, see <http://www.gnu.org/licenses/>.

!> This module defines a Vlasov setup for the Hamiltonian Mean-Field model.
!!
!! Routines are provided to compute the force field, the thermodynamical observables and the energy
!! distribution function.
!!
!! The HMF model has been introduced in
!! M. Antoni & S. Ruffo, Clustering and relaxation in Hamiltonian long-range dynamics, Phys. Rev. E
!! vol. 52, pp. 2361-2374 (1995).
!!
!! Results of Vlasov simulations for the HMF model are found in
!! P. de Buyl, Numerical resolution of the Vlasov equation for the Hamiltonian Mean-Field model, 
!! Commun. Nonlinear Sci. Numer. Simulat. vol. 15, pp. 2133-2139 (2010).
!!

module HMF_module
  use, intrinsic :: ieee_arithmetic, only: ieee_is_nan
  use Vlasov_module
  implicit none
  private
  public :: HMF, newHMF, compute_M, compute_force, compute_phys, compute_moments, compute_edf

  !> This type holds the data to describe a HMF system.
  type HMF
     !> The grid holding the distribution function.
     type(grid) :: V
     !> The x component of the magnetization.
     double precision :: Mx
     !> The y component of the magnetization.
     double precision :: My
     !> The height of the waterbag.
     double precision :: f0
     !> The energy distribution function.
     double precision, allocatable :: edf(:)
     !> Minimum for the energy DF.
     double precision :: e_min
     !> Maximum for the energy DF.
     double precision :: e_max
     !> Step for the energy DF.
     double precision :: de
     !> If true, an external field is applied.
     logical :: is_ext
     !> Optional coupling parameter.
     double precision :: epsilon
     !> External field.
     double precision :: Hfield
     !> I2
     double precision :: I2
     !> I3
     double precision :: I3
  end type HMF
  
contains
  
  !> Initializes the grid and allocates optional diagnostics.
  subroutine newHMF(this, Nx, Nv, vmax, dt, is_ext, epsilon, Hfield, Nedf, status)
    type(HMF), intent(out) :: this
    integer, intent(in) :: Nx, Nv, Nedf
    double precision, intent(in) :: vmax, dt, epsilon, Hfield
    logical, intent(in) :: is_ext
    integer, intent(out) :: status

    call new(this%V, Nx, Nv, vmax, dt, status)
    if (status /= 0) return

    this%is_ext = is_ext
    this%epsilon = epsilon
    this%Hfield = Hfield

    if (Nedf > 0) then
       allocate(this%edf(Nedf), stat=status)
       if (status /= 0) return
       this%e_min = -1.d0
       this%e_max = vmax**2*0.5d0 + 1.d0
       this%de = (this%e_max - this%e_min)/Nedf
    end if
  end subroutine newHMF

  !> Computes the magnetization.
  !!
  !! @param this A type(HMF) variable.
  subroutine compute_M(this)
    type(HMF), intent(inout) :: this

    integer :: i

    this%Mx = 0.d0 ; this%My = 0.d0 ;
    do i=1,this%V%Nx
       this%Mx = this%Mx + cos(get_x(this%V,i)) * this%V%rho(i)
       this%My = this%My + sin(get_x(this%V,i)) * this%V%rho(i)
    end do

    this%Mx = this%Mx * this%V%dx
    this%My = this%My * this%V%dx

  end subroutine compute_M

  !> Computes the force field.
  !!
  !! @param this A type(HMF) variable.
  subroutine compute_force(this)
    type(HMF), intent(inout) :: this
    
    integer :: i

    call compute_M(this)

    if (this%is_ext) then
       do i=1,this%V%Nx
          this%V%force(i) = cos(get_x(this%V,i))*(this%epsilon*this%My) &
               - sin(get_x(this%V,i)) * (this%Mx*this%epsilon + this%Hfield)
       end do
    else
       do i=1,this%V%Nx
          this%V%force(i) = cos(get_x(this%V,i))*this%My - sin(get_x(this%V,i)) * this%Mx
       end do
    end if

  end subroutine compute_force

  !> Computes the macroscopic observables.
  !!
  !! @param this A type(HMF) variable.
  subroutine compute_phys(this)
    type(HMF), intent(inout) :: this

    integer :: i,m
    double precision :: loopf

    if (this%is_ext) then
       this%V%en_int= this%epsilon * 0.5d0 * (1.d0 - this%Mx**2 - this%My**2) + this%Hfield*(1-this%Mx)
    else
       this%V%en_int= 0.5d0 * (1.d0 - this%Mx**2 - this%My**2)
    end if
    this%V%en_kin = 0.d0
    this%V%momentum = 0.d0
    this%V%masse = 0.d0
    this%I2 = 0.d0
    this%I3 = 0.d0
    do i=1,this%V%Nx
       do m=1,this%V%Nv
          loopf = this%V%f(i,m)
          this%V%en_kin = this%V%en_kin + get_v(this%V,m)**2 * loopf
          this%V%momentum = this%V%momentum + get_v(this%V,m) * loopf
          this%I2 = this%I2 + loopf**2
          this%I3 = this%I3 + loopf**3
       end do
    end do
    this%V%masse = sum(this%V%f(1:this%V%Nx,:))
    this%V%en_kin = this%V%en_kin*0.5d0  * this%V%dx * this%V%dv
    this%V%momentum = this%V%momentum    * this%V%dx * this%V%dv
    this%V%masse    = this%V%masse       * this%V%dx * this%V%dv
    this%I2  = this%I2                   * this%V%dx * this%V%dv
    this%I3  = this%I3                   * this%V%dx * this%V%dv
    this%V%energie = this%V%en_int + this%V%en_kin
  end subroutine compute_phys

  !> Computes moments of momentum or the single-particle Hamiltonian.
  subroutine compute_moments(this, moments, energy_moments)
    type(HMF), intent(in) :: this
    double precision, intent(out) :: moments(:)
    logical, intent(in) :: energy_moments
    integer :: i, m, n
    double precision :: value

    moments = 0.d0
    do i=1,this%V%Nx
       do m=1,this%V%Nv
          value = get_v(this%V,m)
          if (energy_moments) then
             value = single_h(value, get_x(this%V,i), this%Mx, this%My, this%epsilon, this%Hfield)
          end if
          do n=1,size(moments)
             moments(n) = moments(n) + value**n * this%V%f(i,m)
          end do
       end do
    end do
    moments = moments * this%V%dx * this%V%dv
  end subroutine compute_moments

  !> Computes the energy distribution function.
  !!
  !! @param this A type(HMF) variable.
  subroutine compute_edf(this, computed)
    type(HMF), intent(inout) :: this

    logical, intent(out) :: computed
    integer :: i, m, n, pos
    double precision :: h, bin

    computed = .false.
    n = size(this%edf)
    this%edf=0.d0
    do i=1,this%V%Nx
       do m=1,this%V%Nv
          h = single_h(get_v(this%V,m), get_x(this%V,i), this% Mx, this% My, this% epsilon, this% Hfield)
          bin = (h-this%e_min)/this%de
          if (ieee_is_nan(bin)) return
          pos = floor(max(0.d0, min(bin, dble(n-1)))) + 1
          this%edf(pos) = this%edf(pos) + this%V%f(i,m)*this%V%dx*this%V%dv/this%de
       end do
    end do
     
    computed = .true.
  end subroutine compute_edf

  pure function single_h(p, theta, Mx, My, epsilon, Hfield) result(h)
    double precision, intent(in) :: p, theta, Mx, My, epsilon, Hfield
    double precision :: h

    h = p**2 / 2 - epsilon * (Mx*cos(theta) + My*sin(theta)) + Hfield*cos(theta)

  end function single_h

end module HMF_module
