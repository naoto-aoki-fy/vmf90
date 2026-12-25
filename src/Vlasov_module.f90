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

!> This module provides facilities to describe a (x,p) phase space grid and to perform
!! operations on it to solve the Vlasov equation with the second order Cheng-Knorr splitting,
!! for now only with cubic spline interpolation.
!!
!! Utility routines are provided for setting up the system and to obtain grid information such
!! as position and velocity, on the basis of the indices, or computation of the position- and 
!! velocity marginals.
!!
!! The storage of the one-particle phase space distribution function is found in the array f.
!! Storage of a copy of f is necessary for the algorithm, as it is written at the moment.
!! 
!! The semi-Lagrangian methodology that is used in this code is found in 
!! E. Sonnendrucker, J. Roche, P. Bertrand and A. Ghizzo. The Semi-Lagrangian Method for the 
!! Numerical Resolution of the Vlasov Equation, J. Comp. Phys. vol. 149, pp. 201-220 (1999).
!!

module Vlasov_module
  use spline_module, only: spline_periodic, spline_natural, spline_2
  implicit none
  private
  public :: grid, new, get_x, get_v, advance_x, advance_v, compute_rho, compute_phi

  double precision, parameter :: PI = 3.1415926535897932384626433832795029d0

  type grid
     integer :: Nx, Nv
     double precision :: xmin, xmax, vmin, vmax
     double precision :: dx, dv, DT
     double precision :: en_int, en_kin, energie, masse, momentum
     double precision, allocatable :: f(:,:)
     double precision, allocatable :: d2(:), copy(:), spline_work(:,:)
     double precision, allocatable :: rho(:), phi(:), force(:)
  end type grid

contains

    !> Allocate the periodic position grid and the interpolation workspace.
    subroutine new(this, Nx, Nv, vmax, dt, status)
      type(grid), intent(out) :: this
      integer, intent(in) :: Nx, Nv
      double precision, intent(in) :: vmax, dt
      integer, intent(out) :: status
      integer :: nwork

      this%Nx = Nx
      this%Nv = Nv
      this%xmin = -PI
      this%xmax = PI
      this%vmin = -vmax
      this%vmax = vmax
      this%dx = (this%xmax-this%xmin)/dble(Nx)
      this%dv = (this%vmax-this%vmin)/dble(Nv-1)
      this%DT = dt
      nwork = max(Nx+1,Nv)

      allocate(this%f(Nx+1,Nv), this%d2(nwork), this%copy(nwork), &
           this%spline_work(nwork,6), this%rho(Nx), this%force(Nx), this%phi(Nv), stat=status)
    end subroutine new

    !> Returns the x coordinate for the type(grid) variable for the column index ix.
    !! @param this A type(grid) variable.
    !! @param ix A column index for the position.
    !! @return x.
    double precision function get_x(this,ix)
      type(grid), intent(in) :: this
      integer, intent(in) :: ix
      get_x = this%xmin + (ix-1)*this%dx
    end function get_x
    !> Returns the v coordinate for the type(grid) variable for the row index mv.
    !! @param this A type(grid) variable.
    !! @param mv A row index for the velocity.
    !! @return v.
    double precision function get_v(this,mv)
      type(grid), intent(in) :: this
      integer, intent(in) :: mv
      get_v = this%vmin + (mv-1)*this%dv
    end function get_v


    !> Advances the solution f by spline interpolation in the x-direction.
    !!
    !! @param this A type(grid) variable.
    !! @param h fraction of timestep this%DT to use.
    subroutine advance_x(this, h)
      type(grid), intent(inout) :: this
      double precision, intent(in) :: h

      integer :: i, m, l
      double precision :: x

      ! the last column is set to be equal to the first to allow interpolation beyond xmin+Nx*dx (up to xmax!)
      this%f(this%Nx+1,:) = this%f(1,:)

      l = size(this% f, dim=1)

      do m=1,this%Nv
         this% copy(1:l) = this% f(:,m)
         call spline_periodic(this%copy(1:this%Nx), this%dx, this%d2(1:this%Nx), this%spline_work)
         this% d2(this%Nx+1) = this% d2(1)
         do i=1,this%Nx
            x = get_x(this,i)-this%DT*h*get_v(this,m)
            if (x.le.this%xmin) x = x + this%xmax-this%xmin
            if (x.ge.this%xmax) x = x - (this%xmax-this%xmin)
            ! A large drift can cross more than one period.
            if (x.lt.this%xmin .or. x.ge.this%xmax) then
               x = this%xmin + modulo(x-this%xmin, this%xmax-this%xmin)
            end if

            this%f(i,m) = spline_2(this% copy(1:l), this% dx, this% d2(1:l), x - this% xmin)

         end do
      end do

    end subroutine advance_x

    !> Advances the solution f by spline interpolation in the v-direction.
    !!
    !! @param this A type(grid) variable.
    !! @param h fraction of timestep this%DT to use.
    subroutine advance_v(this, h)
      type(grid), intent(inout) :: this
      double precision, intent(in) :: h

      integer :: i, m, l
      double precision :: v

      l = size(this% f, dim=2)

      do i=1,this%Nx
         this% copy(1:l) = this% f(i,:)
         call spline_natural(this% copy(1:l), this% dv, this% d2(1:l), this%spline_work)
         do m=1,this%Nv
            v = get_v(this,m)-this%DT*h*this%force(i)
            if (v-this% vmin.le.0.d0 .or. v-this%vmin.ge.this%vmax-this%vmin) then
               this%f(i,m) = 0.d0
            else
               this%f(i,m) = spline_2(this% copy(1:l), this% dv, this% d2(1:l), v - this% vmin)
            end if
         end do
      end do

    end subroutine advance_v

    !> Computes the position-wise marginal distribution.
    !!
    !! \f$ \rho_i = \int_{-v_{max}}^{v_{max}} f(x,v) dv \f$
    !! @param this A type(grid) variable.
    subroutine compute_rho(this)
      type(grid), intent(inout) :: this

      integer i

      do i=1,this%Nx
         this%rho(i) = sum(this%f(i,:))
         this%rho(i) = this%rho(i) * this%dv
      end do
    
    end subroutine compute_rho

    !> Computes the velocity-wise marginal distribution.
    !!
    !! \f$ \phi_i = \int_{-x_{max}}^{x_{max}} f(x,v) dx \f$
    !! @param this A type(grid) variable.
    subroutine compute_phi(this)
      type(grid), intent(inout) :: this
      
      integer m

      do m=1,this%Nv
         this%phi(m) = sum(this%f(1:this%Nx,m))
         this%phi(m) = this%phi(m) * this%dx
      end do

    end subroutine compute_phi

end module Vlasov_module
