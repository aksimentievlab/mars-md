
#pragma once
#include "Interactions/Nonbonded/GridGridKernels.h"
#include "Objects/DeviceRigidBody.h"
#include "Objects/RigidBodyForcePairs.h"
#include "System/PeriodicBox.h"
#include "Types/BaseGridDevice.h"

namespace MARS {

/**
 * @brief One (RB-instance-pair, grid-pair) task for the batched force kernel,
 *        built on-device by RBGridCullKernel.
 *
 * rb_j == -1 marks a type-PMF term (RigidBodyGridPair::is_pmf): the PMF grid
 * is a fixed external field in the lab frame (no orientation/position
 * transform, no reaction body), unlike a true RB-RB pair where rb_j is the
 * potential-owning instance and receives the Newton's-third-law reaction.
 */
struct RBGridWork {
	Matrix3 basis_rho;
	Matrix3 basis_u_inv;
	Vector3 origin_offset; // origin_rho_minus_origin_u, lab frame
	Vector3 rho_shift;	   ///< R_i * rho.origin: rb_i position -> rho origin, lab frame
	Vector3 u_shift;	   ///< R_j * u.origin: rb_j position -> u origin (0 for PMF)
	int rho_grid_id;
	int u_grid_id;
	int rb_i;
	int rb_j;
	InterpolationOrder scheme;
	idx_t num_blocks;
	idx_t block_offset;
	mars_real smd_force_scale = mars_real(1.0); ///< rigidBodyGridGridPeriod N on update steps (legacy impulse)
	mars_real pair_scale = mars_real(1.0); ///< RigidBodyGridPair::pair_scale (force + energy)
};

/**
 * @brief Body-frame bounding sphere of a grid (conservative).
 * @param g       Grid view
 * @param center  Out: sphere center, body frame
 * @param radius  Out: sphere radius (Å), half voxel padding per axis
 */
HOST DEVICE inline void
rb_grid_bounding_sphere(const BaseGridView<mars_real>& g, Vector3& center, mars_real& radius) {
	const Vector3 half(mars_real(0.5) * static_cast<mars_real>(g.dimensions.x - 1),
					   mars_real(0.5) * static_cast<mars_real>(g.dimensions.y - 1),
					   mars_real(0.5) * static_cast<mars_real>(g.dimensions.z - 1));
	center = g.origin + g.basis.transform(half);
	radius = mars_real(0.5) * (static_cast<mars_real>(g.dimensions.x) *
								   g.basis.transform(Vector3(1.0, 0.0, 0.0)).length() +
							   static_cast<mars_real>(g.dimensions.y) *
								   g.basis.transform(Vector3(0.0, 1.0, 0.0)).length() +
							   static_cast<mars_real>(g.dimensions.z) *
								   g.basis.transform(Vector3(0.0, 0.0, 1.0)).length());
}

/**
 * @brief Cull RB-instance-pair x grid-pair candidates by grid overlap and
 *        append survivors to the worklist, precomputing each item's lab-frame
 *        transform and block count. Candidates are pre-expanded on the host from
 * 				RigidBodyForcePairList's type-level pairs, expansion is static for the run (RB
 * 				counts/types don't change)
 */
struct RBGridCullKernel {
	ConstRigidBodyView rb;
	const int2* __restrict__ candidate_pairs;	// (rb_a, rb_b); rb_b == rb_a for is_pmf candidates
	const int* __restrict__ candidate_pair_idx; // index into grid_pairs
	const RigidBodyGridPair* __restrict__ grid_pairs;
	const BaseGridView<mars_real>* __restrict__ grid_views; // indexed by grid_id
	idx_t num_candidates;
	idx_t step;
	idx_t threads_per_block;
	InterpolationOrder scheme;

	RBGridWork* __restrict__ work_out;
	unsigned int* __restrict__ work_count; // atomic counter, caller resets to 0 before launch
	idx_t capacity;
	unsigned int* __restrict__ overflow_flag; // atomic counter, caller resets to 0 before launch
	PeriodicBox box{};						  ///< Minimum image for rb_b; default = open (no wrap)

	KERNEL_FUNC void operator()(idx_t idx) const {
		if (idx >= num_candidates)
			return;

		const int2 pair = candidate_pairs[idx];
		const int rb_a = pair.x;
		const int rb_b = pair.y;
		const RigidBodyGridPair& gp = grid_pairs[candidate_pair_idx[idx]];

		if (gp.update_period > 1 && (step % static_cast<size_t>(gp.update_period)) != 0)
			return;

		const Vector3 pos_a = rb.position[rb_a];
		const Matrix3 R_a = rb.orientation[rb_a];
		const BaseGridView<mars_real> rho_grid = grid_views[gp.grid_id_rho];
		const BaseGridView<mars_real> u_grid = grid_views[gp.grid_id_u];

		// rb_b's nearest periodic image relative to rb_a
		const Vector3 pos_b = gp.is_pmf ? pos_a : pos_a - box.wrap_diff(pos_a - rb.position[rb_b]);

		// No cutoff: grids that cannot overlap contribute exactly zero
		if (!gp.is_pmf) {
			Vector3 c_rho, c_u;
			mars_real r_rho, r_u;
			rb_grid_bounding_sphere(rho_grid, c_rho, r_rho);
			rb_grid_bounding_sphere(u_grid, c_u, r_u);
			const Vector3 dr = (pos_a + R_a * c_rho) - (pos_b + rb.orientation[rb_b] * c_u);
			const mars_real r_sum = r_rho + r_u;
			if (dr.length2() > r_sum * r_sum)
				return;
		}

		RBGridWork w;
		w.rho_grid_id = gp.grid_id_rho;
		w.u_grid_id = gp.grid_id_u;
		w.scheme = scheme;
		w.rb_i = rb_a;
		w.basis_rho = R_a * rho_grid.basis;
		w.rho_shift = R_a * rho_grid.origin;

		if (gp.is_pmf) {
			// External field: fixed in the lab frame, no second body.
			// Image of rb_a whose rho centre is nearest the PMF centre.
			Vector3 c_rho, c_u;
			mars_real r_rho, r_u;
			rb_grid_bounding_sphere(rho_grid, c_rho, r_rho);
			rb_grid_bounding_sphere(u_grid, c_u, r_u);
			const Vector3 d = pos_a + R_a * c_rho - c_u;
			const Vector3 pos_img = pos_a + box.wrap_diff(d) - d;
			w.basis_u_inv = u_grid.basis_inv;
			w.origin_offset = (w.rho_shift + pos_img) - u_grid.origin;
			w.u_shift = Vector3(0,0,0);
			w.rb_j = -1;
		} else {
			const Matrix3 R_b = rb.orientation[rb_b];
			w.basis_u_inv = (R_b * u_grid.basis).inverse();
			w.u_shift = R_b * u_grid.origin;
			w.origin_offset = (w.rho_shift + pos_a) - (w.u_shift + pos_b);
			w.rb_j = rb_b;
		}

		w.num_blocks = (rho_grid.size() + threads_per_block - 1) / threads_per_block;
		w.smd_force_scale = gp.update_period > 1 ? static_cast<mars_real>(gp.update_period) : 1.0f;
		w.pair_scale = gp.pair_scale;

		const unsigned int slot = atomic_fetch_add(work_count, 1u);
		if (slot >= static_cast<unsigned int>(capacity)) {
			atomic_fetch_add(overflow_flag, 1u);
			return;
		}
		work_out[slot] = w;
	}
};

/**
 * @brief Exclusive prefix sum of work[].num_blocks -> work[].block_offset,
 *        plus the total block count Kernel B's block-to-work-item search needs.
 * Workitem launch: one group of block_size threads (segment sums + shared scan).
 * Plain launch: serial fallback on thread 0.
 * Shared memory (workitem): block_size * sizeof(idx_t).
 */
struct RBGridPrefixSumKernel {
	RBGridWork* __restrict__ work;
	const unsigned int* __restrict__ work_count;
	unsigned int* __restrict__ total_blocks;
	idx_t block_size = 1; ///< Threads in the single launched group (workitem path)

	template<typename WorkItemT>
	KERNEL_FUNC void operator()(size_t, WorkItemT& item) const {
		idx_t* s = item.template get_shared_mem<idx_t>(0);
		const idx_t tid = item.local_id();
		const idx_t n = static_cast<idx_t>(*work_count);
		const idx_t seg = (n + block_size - 1) / block_size;
		const idx_t begin = tid * seg < n ? tid * seg : n;
		const idx_t end = begin + seg < n ? begin + seg : n;

		idx_t sum = 0;
		for (idx_t i = begin; i < end; ++i)
			sum += work[i].num_blocks;
		s[tid] = sum;
		item.barrier();

		for (idx_t off = 1; off < block_size; off <<= 1) {
			const idx_t t = tid >= off ? s[tid - off] : 0;
			item.barrier();
			s[tid] += t;
			item.barrier();
		}

		idx_t offset = s[tid] - sum;
		for (idx_t i = begin; i < end; ++i) {
			work[i].block_offset = offset;
			offset += work[i].num_blocks;
		}
		if (tid == block_size - 1)
			*total_blocks = static_cast<unsigned int>(s[tid]);
	}

	KERNEL_FUNC void operator()(idx_t idx) const {
		if (idx != 0)
			return;
		idx_t offset = 0;
		const unsigned int n = *work_count;
		for (unsigned int i = 0; i < n; ++i) {
			work[i].block_offset = offset;
			offset += work[i].num_blocks;
		}
		*total_blocks = static_cast<unsigned int>(offset);
	}
};

/**
 * @brief Locate which work item a given block belongs to via binary search
 *        over the (sorted, since it's a prefix sum) block_offset field.
 */
HOST DEVICE inline idx_t
rb_grid_locate_work_item(const RBGridWork* __restrict__ work, unsigned int count, idx_t block_id) {
	idx_t lo = 0;
	idx_t hi = static_cast<idx_t>(count) - 1;
	while (lo < hi) {
		const idx_t mid = lo + (hi - lo + 1) / 2;
		if (work[mid].block_offset <= block_id)
			lo = mid;
		else
			hi = mid - 1;
	}
	return lo;
}

/**
 * @brief Batched grid-grid force/torque on rb_i; rb_j gets the exact reaction.
 * Torques are about each body's position (shifted from the grid origins).
 * Grid-stride: num_groups groups loop over the culled *total_blocks.
 * Pair energy split half/half into force.t; external PMF (rb_j < 0) all to rb_i.
 */
struct RBGridBatchedForceKernel {
	RigidBodyView rb;
	const RBGridWork* __restrict__ work;
	const unsigned int* __restrict__ work_count;
	const unsigned int* __restrict__ total_blocks;
	const BaseGridView<mars_real>* __restrict__ grid_views;
	idx_t block_size;
	idx_t num_groups; ///< Launched group count (grid-stride step); 0 = one block per group

	template<typename WorkItemT>
	KERNEL_FUNC void operator()(size_t, WorkItemT& item) const {
		Vector3* force = item.template get_shared_mem<Vector3>(0);
		Vector3* torque = item.template get_shared_mem<Vector3>(block_size * sizeof(Vector3));

		const idx_t tid = item.local_id();
		const idx_t n_blocks = static_cast<idx_t>(*total_blocks);
		const unsigned int n_work = *work_count;
		const idx_t step = num_groups > 0 ? num_groups : n_blocks;

		for (idx_t block_id = item.group_id(); block_id < n_blocks; block_id += step) {
			const idx_t item_idx = rb_grid_locate_work_item(work, n_work, block_id);
			const RBGridWork w = work[item_idx];

			Vector3 f_acc(0.0f);
			Vector3 t_acc(0.0f);
			const BaseGridView<mars_real> rho = grid_views[w.rho_grid_id];
			const BaseGridView<mars_real> u = grid_views[w.u_grid_id];
			const idx_t slice = block_id - w.block_offset;
			const idx_t stride = block_size * w.num_blocks;
			for (idx_t i = slice * block_size + tid; i < rho.size(); i += stride) {
				Vector3 f, t;
				gridgrid_detail::grid_grid_voxel_force_torque(rho,
															  u,
															  w.basis_rho,
															  w.basis_u_inv,
															  w.origin_offset,
															  i,
															  w.scheme,
															  f,
															  t);
				f_acc += f;
				f_acc.t += f.t;
				t_acc += t;
			}
			force[tid] = f_acc;
			torque[tid] = t_acc;

			item.barrier();
			for (idx_t offset = block_size / 2; offset > 0; offset >>= 1) {
				if (tid < offset) {
					force[tid] += force[tid + offset];
					force[tid].t += force[tid + offset].t;
					torque[tid] += torque[tid + offset];
				}
				item.barrier();
			}

			if (tid == 0) {
				force[0] *= w.pair_scale * w.smd_force_scale; // xyz only
				force[0].t *= w.pair_scale;					  // energy: no impulse factor
				torque[0] *= w.pair_scale * w.smd_force_scale;
				Vector3 force_i = force[0];
				if (w.rb_j >= 0)
					force_i.t *= 0.5f;
				// Torques are reduced about the grid origins; shift to body positions.
				const Vector3 torque_i = torque[0] + w.rho_shift.cross(force[0]);
				atomic_add(&rb.force[w.rb_i], force_i);
				atomic_add(&rb.torque[w.rb_i], torque_i);
				if (w.rb_j >= 0) {
					Vector3 reaction_force = -force[0];
					reaction_force.t = force_i.t;
					const Vector3 reaction_torque = -(torque[0] + w.origin_offset.cross(force[0])) +
													w.u_shift.cross(reaction_force);
					atomic_add(&rb.force[w.rb_j], reaction_force);
					atomic_add(&rb.torque[w.rb_j], reaction_torque);
				}
			}
			item.barrier(); // shared mem reused next iteration
		}
	}
};

} // namespace MARS

#ifdef USE_CUDA
#include "Backend/CUDA/KernelHelper.cuh"
namespace MARS {
extern template Event launch_cuda_kernel(const Resource& resource,
										 const KernelConfig& config,
										 RBGridCullKernel kernel_func);
extern template Event launch_cuda_kernel(const Resource& resource,
										 const KernelConfig& config,
										 RBGridPrefixSumKernel kernel_func);
extern template Event launch_cuda_kernel_with_workitem(const Resource& resource,
													   const KernelConfig& config,
													   RBGridPrefixSumKernel kernel_func);
extern template Event launch_cuda_kernel_with_workitem(const Resource& resource,
													   const KernelConfig& config,
													   RBGridBatchedForceKernel kernel_func);
} // namespace MARS
#endif

#ifdef USE_SYCL
#include <sycl/sycl.hpp>
template<>
struct sycl::is_device_copyable<MARS::RBGridCullKernel> : std::true_type {};
template<>
struct sycl::is_device_copyable<MARS::RBGridPrefixSumKernel> : std::true_type {};
template<>
struct sycl::is_device_copyable<MARS::RBGridBatchedForceKernel> : std::true_type {};
#endif
