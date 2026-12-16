! This file is part of vmf90 and is distributed under the GNU General Public License,
! version 3 or later. See LICENSE for details.

!> HDF5 readers for HMF initial conditions.
module HMF_input
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use, intrinsic :: iso_fortran_env, only: error_unit, int64
  use HDF5
  use Vlasov_module, only: grid
  implicit none
  private
  public :: read_external_distribution, read_snapshot_distribution

  character(len=*), parameter :: snapshot_value = '/fields/f/value'
  character(len=*), parameter :: snapshot_step = '/fields/f/step'
  character(len=*), parameter :: snapshot_time = '/fields/f/time'

  type input_file
     integer(HID_T) :: file_id = -1, dataset_id = -1, space_id = -1, memory_id = -1
     character(len=:), allocatable :: filename, dataset
  end type input_file

contains

  subroutine read_external_distribution(filename, dataset, f)
    character(len=*), intent(in) :: filename, dataset
    double precision, intent(out) :: f(:,:)
    type(input_file) :: input
    integer(HSIZE_T) :: dims(2)
    integer :: status

    call open_input(input, filename)
    call open_dataset(input, dataset, dims, H5T_FLOAT_F)
    ! HDF5 Fortran dimensions are reversed relative to h5py's (Nv, Nx).
    if (any(dims /= shape(f, kind=HSIZE_T))) call input_error(input, 'expected h5py shape (Nv, Nx)')
    call h5dread_f(input%dataset_id, H5T_NATIVE_DOUBLE, f, dims, status)
    call check_hdf(input, status, 'cannot read distribution')
    call close_input(input)
  end subroutine read_external_distribution

  subroutine read_snapshot_distribution(filename, this, step, time, f)
    character(len=*), intent(in) :: filename
    type(grid), intent(in) :: this
    integer, intent(inout) :: step
    double precision, intent(out) :: time, f(:,:)
    type(input_file) :: input
    integer(int64), allocatable :: steps(:)
    integer(HSIZE_T) :: dims(3), count(3), offset(3), mem_dims(2), records
    double precision :: time_value(1)
    integer :: status
    integer(HSIZE_T) :: index

    call open_input(input, filename)
    call check_grid_integer(input, '/parameters/Nx', this%Nx)
    call check_grid_integer(input, '/parameters/Nv', this%Nv)
    call check_grid_double(input, '/parameters/xmin', this%xmin)
    call check_grid_double(input, '/parameters/xmax', this%xmax)
    call check_grid_double(input, '/parameters/vmin', this%vmin)
    call check_grid_double(input, '/parameters/vmax', this%vmax)
    call check_grid_double(input, '/parameters/dx', this%dx)
    call check_grid_double(input, '/parameters/dv', this%dv)

    call open_dataset(input, snapshot_step, dims(:1), H5T_INTEGER_F)
    records = dims(1)
    if (records == 0) call input_error(input, 'snapshot contains no saved steps')
    allocate(steps(records), stat=status)
    if (status /= 0) call input_error(input, 'cannot allocate saved step list')
    call h5dread_f(input%dataset_id, h5kind_to_type(int64, H5_INTEGER_KIND), steps, dims(:1), status)
    call check_hdf(input, status, 'cannot read saved steps')
    if (steps(1) < 0 .or. any(steps(2:) <= steps(:records-1))) then
       call input_error(input, 'saved steps must be nonnegative and strictly increasing')
    end if
    if (steps(records) > huge(step)) call input_error(input, 'saved step exceeds the supported integer range')
    index = records
    if (step /= -1) index = findloc(steps, int(step, int64), dim=1, kind=HSIZE_T)
    if (index == 0) call input_error(input, 'requested IC_step was not saved')
    step = int(steps(index))
    call close_dataset(input)

    call open_dataset(input, snapshot_time, dims(:1), H5T_FLOAT_F)
    if (dims(1) /= records) call input_error(input, 'time and step lengths differ')
    offset(1) = index - 1
    count(1) = 1
    call select_slice(input, offset(:1), count(:1), count(:1))
    call h5dread_f(input%dataset_id, H5T_NATIVE_DOUBLE, time_value, count(:1), status, &
         mem_space_id=input%memory_id, file_space_id=input%space_id)
    call check_hdf(input, status, 'cannot read saved time')
    time = time_value(1)
    if (.not. ieee_is_finite(time)) call input_error(input, 'saved time is not finite')
    call close_dataset(input)

    call open_dataset(input, snapshot_value, dims, H5T_FLOAT_F)
    mem_dims = shape(f, kind=HSIZE_T)
    if (any(dims /= [mem_dims(1) + 1, mem_dims(2), records])) then
       call input_error(input, 'expected h5py shape (saved steps, Nv, Nx+1)')
    end if
    ! Import only one time slice and exclude the stored periodic endpoint.
    offset = [0_HSIZE_T, 0_HSIZE_T, index - 1]
    count = [mem_dims, 1_HSIZE_T]
    call select_slice(input, offset, count, mem_dims)
    call h5dread_f(input%dataset_id, H5T_NATIVE_DOUBLE, f, mem_dims, status, &
         mem_space_id=input%memory_id, file_space_id=input%space_id)
    call check_hdf(input, status, 'cannot read saved distribution')
    call close_input(input)
  end subroutine read_snapshot_distribution

  subroutine check_grid_integer(input, path, expected)
    type(input_file), intent(inout) :: input
    character(len=*), intent(in) :: path
    integer, intent(in) :: expected
    integer(HSIZE_T) :: scalar(0)
    integer :: status
    integer(int64) :: value

    call open_dataset(input, path, scalar, H5T_INTEGER_F)
    call h5dread_f(input%dataset_id, h5kind_to_type(int64, H5_INTEGER_KIND), value, [1_HSIZE_T], status)
    call check_hdf(input, status, 'cannot read grid parameter')
    if (value /= expected) call input_error(input, 'grid parameter differs from HMF_in')
    call close_dataset(input)
  end subroutine check_grid_integer

  subroutine check_grid_double(input, path, expected)
    type(input_file), intent(inout) :: input
    character(len=*), intent(in) :: path
    double precision, intent(in) :: expected
    integer(HSIZE_T) :: scalar(0)
    integer :: status
    double precision :: value

    call open_dataset(input, path, scalar, H5T_FLOAT_F)
    call h5dread_f(input%dataset_id, H5T_NATIVE_DOUBLE, value, [1_HSIZE_T], status)
    call check_hdf(input, status, 'cannot read grid parameter')
    if (.not. ieee_is_finite(value)) call input_error(input, 'grid parameter is not finite')
    if (abs(value - expected) > 32*epsilon(expected)*abs(expected)) then
       call input_error(input, 'grid parameter differs from HMF_in')
    end if
    call close_dataset(input)
  end subroutine check_grid_double

  subroutine open_input(input, filename)
    type(input_file), intent(out) :: input
    character(len=*), intent(in) :: filename
    integer :: status

    input%filename = filename
    input%dataset = ''
    call h5fopen_f(filename, H5F_ACC_RDONLY_F, input%file_id, status)
    call check_hdf(input, status, 'cannot open input HDF5 file')
  end subroutine open_input

  subroutine open_dataset(input, path, dims, type_class)
    type(input_file), intent(inout) :: input
    character(len=*), intent(in) :: path
    integer(HSIZE_T), intent(out) :: dims(:)
    integer, intent(in) :: type_class
    integer(HSIZE_T) :: max_dims(size(dims))
    integer(HID_T) :: datatype
    integer :: status, close_status, rank, space_class, actual_type
    logical :: little_endian, big_endian

    input%dataset = path
    call h5dopen_f(input%file_id, path, input%dataset_id, status)
    call check_hdf(input, status, 'cannot open dataset')
    call h5dget_space_f(input%dataset_id, input%space_id, status)
    call check_hdf(input, status, 'cannot get dataset space')
    call h5sget_simple_extent_type_f(input%space_id, space_class, status)
    call check_hdf(input, status, 'cannot get dataset space type')
    call h5sget_simple_extent_ndims_f(input%space_id, rank, status)
    call check_hdf(input, status, 'cannot get dataset rank')
    if (rank /= size(dims) .or. space_class == H5S_NULL_F) call input_error(input, 'wrong dataset rank or null space')
    if (rank > 0) then
       call h5sget_simple_extent_dims_f(input%space_id, dims, max_dims, status)
       call check_hdf(input, status, 'cannot get dataset dimensions')
    end if

    call h5dget_type_f(input%dataset_id, datatype, status)
    call check_hdf(input, status, 'cannot get dataset type')
    if (type_class == H5T_FLOAT_F) then
       call h5tequal_f(datatype, H5T_IEEE_F64LE, little_endian, status)
       if (status >= 0) call h5tequal_f(datatype, H5T_IEEE_F64BE, big_endian, status)
       call h5tclose_f(datatype, close_status)
       call check_hdf(input, status, 'cannot compare dataset type')
       call check_hdf(input, close_status, 'cannot close dataset type')
       if (.not. (little_endian .or. big_endian)) call input_error(input, 'expected double-precision floating point')
    else
       call h5tget_class_f(datatype, actual_type, status)
       call h5tclose_f(datatype, close_status)
       call check_hdf(input, status, 'cannot get dataset type class')
       call check_hdf(input, close_status, 'cannot close dataset type')
       if (actual_type /= type_class) call input_error(input, 'expected integer data')
    end if
  end subroutine open_dataset

  subroutine select_slice(input, offset, count, memory_dims)
    type(input_file), intent(inout) :: input
    integer(HSIZE_T), intent(in) :: offset(:), count(:), memory_dims(:)
    integer :: status

    call h5sselect_hyperslab_f(input%space_id, H5S_SELECT_SET_F, offset, count, status)
    call check_hdf(input, status, 'cannot select snapshot slice')
    call h5screate_simple_f(size(memory_dims), memory_dims, input%memory_id, status)
    call check_hdf(input, status, 'cannot create snapshot memory space')
  end subroutine select_slice

  subroutine close_dataset(input)
    type(input_file), intent(inout) :: input
    integer :: status

    if (input%memory_id >= 0) call h5sclose_f(input%memory_id, status)
    if (input%space_id >= 0) call h5sclose_f(input%space_id, status)
    if (input%dataset_id >= 0) call h5dclose_f(input%dataset_id, status)
    input%memory_id = -1
    input%space_id = -1
    input%dataset_id = -1
  end subroutine close_dataset

  subroutine close_input(input)
    type(input_file), intent(inout) :: input
    integer :: status

    call close_dataset(input)
    if (input%file_id >= 0) call h5fclose_f(input%file_id, status)
    input%file_id = -1
  end subroutine close_input

  subroutine check_hdf(input, status, message)
    type(input_file), intent(inout) :: input
    integer, intent(in) :: status
    character(len=*), intent(in) :: message

    if (status < 0) call input_error(input, message)
  end subroutine check_hdf

  subroutine input_error(input, message)
    type(input_file), intent(inout) :: input
    character(len=*), intent(in) :: message

    write(error_unit, '(a)') 'HDF5 initial condition in '//input%filename//' '//input%dataset//': '//message
    call close_input(input)
    error stop 1
  end subroutine input_error

end module HMF_input
