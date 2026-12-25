/* Public interface for libhmf. See doc/index.md for the API contract. */
#ifndef HMF_H
#define HMF_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void *hmf_handle;

enum hmf_status {
    HMF_OK = 0,
    HMF_INVALID_ARGUMENT = 1,
    HMF_ALLOCATION_FAILED = 2,
    HMF_UNINITIALIZED = 3,
    HMF_DISABLED = 4,
    HMF_INVALID_DISTRIBUTION = 5,
    HMF_NUMERIC_ERROR = 6
};

enum hmf_model { HMF_STANDARD = 0, HMF_EXTERNAL = 1 };
enum hmf_normalization { HMF_NORM_NONE = 0, HMF_NORM_AUTO = 1, HMF_NORM_CHECK = 2 };

typedef struct {
    double time, mass, energy, momentum, mx, my, i2, i3, en_int, en_kin;
} hmf_observables;

/* out must point to a NULL handle. Destroying a NULL handle succeeds. */
int hmf_create(hmf_handle *out, int nx, int nv, double vmax, double dt, int n_steps,
               int model, double epsilon, double hfield, int n_pmoments, int n_hmoments,
               int edf_bins);
int hmf_destroy(hmf_handle *handle);

/* f has nv rows of nx doubles, with position varying fastest. */
int hmf_set_f(hmf_handle handle, const double *f, int nx, int nv,
              int normalization, int allow_negative);
int hmf_get_f(hmf_handle handle, double *f, int nx, int nv);
int hmf_advance(hmf_handle handle);

int hmf_get_time(hmf_handle handle, double *time);
int hmf_get_grid(hmf_handle handle, double *theta, size_t nx, double *p, size_t nv);
int hmf_get_rho(hmf_handle handle, double *rho, size_t nx);
int hmf_get_phi(hmf_handle handle, double *phi, size_t nv);
int hmf_get_magnetization(hmf_handle handle, double mx_my[2]);
int hmf_get_observables(hmf_handle handle, hmf_observables *out);
int hmf_get_pn(hmf_handle handle, double *pn, size_t n);
int hmf_get_hn(hmf_handle handle, double *hn, size_t n);
/* edges has n_bins + 1 elements and values has n_bins elements. */
int hmf_get_edf(hmf_handle handle, double *edges, double *values, size_t n_bins);

/* The returned string is static and must not be freed. */
const char *hmf_strerror(int status);

#ifdef __cplusplus
}
#endif

#endif
