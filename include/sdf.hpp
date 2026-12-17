#ifndef SDF_HPP
#define SDF_HPP

#include <hip/hip_runtime.h>
#include <geometry.hpp>


// General tetrahedron normal calculation from Inigo Quilez.
// except HIP float3 values have no GLSL-style component swizzling
template <auto EvalFunc>
__device__ float3 generalNormal(float3 p, const void* data) {
    const float h = 0.0001f;
    const float2 k = make_float2(1.0f, -1.0f);

    const float3 xyy = make_float3(k.x, k.y, k.y);
    const float3 yyx = make_float3(k.y, k.y, k.x);
    const float3 yxy = make_float3(k.y, k.x, k.y);
    const float3 xxx = make_float3(k.x, k.x, k.x);

    return normalize(xyy * EvalFunc(p + xyy * h, data) +
                     yyx * EvalFunc(p + yyx * h, data) +
                     yxy * EvalFunc(p + yxy * h, data) +
                     xxx * EvalFunc(p + xxx * h, data));
}

// Helper kernel to grab device function pointers into host memory
template <auto EvalFunc, auto NormalFunc = nullptr>
__global__ void fetchDeviceFnPtrsKernel(
    float  (**outEval)(float3, const void*),
    float3 (**outNormal)(float3, const void*)
) {
    *outEval = EvalFunc;
    if constexpr (std::is_same_v<decltype(NormalFunc), std::nullptr_t>) {
        *outNormal = generalNormal<EvalFunc>;
    } else {
        *outNormal = NormalFunc;
    }
}

struct SDF {
    using EvalFn   = float  (*)(float3 p, const void* data);
    using NormalFn = float3 (*)(float3 p, const void* data);

    EvalFn   evalFn   = nullptr;
    NormalFn normalFn = nullptr;
    void*    d_data   = nullptr;
    size_t   dataSize = 0;

    __device__ float operator()(float3 p) const {
        return evalFn(p, d_data);
    }

    __device__ float3 normal(float3 p) const {
        return normalFn(p, d_data);
    }

    // same idea as bvh, to let the CPU do the building
    // in case we pass in no normal function we take the generic one
    template <auto EvalFunc, auto NormalFunc = nullptr, typename Params>
    void upload(const Params& host_params) {
        free();

        dataSize = sizeof(Params);
        HIP_CHECK(hipMalloc(&d_data, dataSize));
        HIP_CHECK(hipMemcpy(d_data, &host_params, dataSize, hipMemcpyHostToDevice));

        EvalFn*   d_evalPtr   = nullptr;
        NormalFn* d_normalPtr = nullptr;
        HIP_CHECK(hipMalloc(&d_evalPtr, sizeof(EvalFn)));
        HIP_CHECK(hipMalloc(&d_normalPtr, sizeof(NormalFn)));

        hipLaunchKernelGGL((fetchDeviceFnPtrsKernel<EvalFunc, NormalFunc>),
                           dim3(1), dim3(1), 0, 0, d_evalPtr, d_normalPtr);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());

        HIP_CHECK(hipMemcpy(&evalFn, d_evalPtr, sizeof(EvalFn), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(&normalFn, d_normalPtr, sizeof(NormalFn), hipMemcpyDeviceToHost));

        HIP_CHECK(hipFree(d_evalPtr));
        HIP_CHECK(hipFree(d_normalPtr));
    }

    template <typename Params>
    void updateParams(const Params& host_params) {
        HIP_CHECK(hipMemcpy(d_data, &host_params, sizeof(Params), hipMemcpyHostToDevice));
    }

    void free() {
        if (d_data) {
            HIP_CHECK(hipFree(d_data));
            d_data = nullptr;
            dataSize = 0;
        }
    }
};

template <auto EvalFunc, auto NormalFunc>
__global__ void bindKernel(SDF* targetSDF, void* newDataPtr, size_t newDataSize) {
    targetSDF->evalFn   = EvalFunc;
    targetSDF->normalFn = NormalFunc;
    targetSDF->d_data   = newDataPtr;
    targetSDF->dataSize = newDataSize;
}

template <auto EvalFunc, auto NormalFunc, typename Params>
void swapFunction(SDF* d_sdf, const Params& params) {
    SDF hostCopy{};
    HIP_CHECK(hipMemcpy(&hostCopy, d_sdf, sizeof(SDF), hipMemcpyDeviceToHost));
    hostCopy.free();

    void* newData = nullptr;
    HIP_CHECK(hipMalloc(&newData, sizeof(Params)));
    HIP_CHECK(hipMemcpy(newData, &params, sizeof(Params), hipMemcpyHostToDevice));

    hipLaunchKernelGGL((bindKernel<EvalFunc, NormalFunc>),
                       dim3(1), dim3(1), 0, 0, d_sdf, newData, sizeof(Params));
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
}


// ## Custom SDFs here ### //

struct TorusParams { float majorR; float minorR; float3 center; };

// SDF and Normal function courtesy of Inigo Quilez
__host__ __device__ float sdTorus( float3 p, const void* raw)
{
    // torus lying in the XY plane (axis = Z), then tilted 45 degrees around the X axis
    const TorusParams* t = static_cast<const TorusParams*>(raw);
    p = p - t->center;

    constexpr float c = 0.70710678118f;
    float3 local = float3(p.x, c * p.y + c * p.z, -c * p.y + c * p.z);

    // q = (distance from the ring's center circle in-plane, height off the plane)
    float2 q = float2(hypotf(local.x, local.y) - t->majorR, local.z);
    return hypotf(q.x, q.y) - t->minorR;
}

__host__ __device__ float3 normalTorus( float3 pos, const void* raw)
{
    float majorR = static_cast<const TorusParams*>(raw)->majorR;
    float minorR = static_cast<const TorusParams*>(raw)->minorR;
    pos = pos - static_cast<const TorusParams*>(raw)->center;

    constexpr float c = 0.70710678118f;
    float3 local = float3(pos.x, c * pos.y + c * pos.z, -c * pos.y + c * pos.z);
    float3 localNormal = normalize(
        local * (dot(local, local) - minorR * minorR - majorR * majorR *
                 float3(1.0f, 1.0f, -1.0f)));

    return float3(localNormal.x,
                  c * localNormal.y - c * localNormal.z,
                  c * localNormal.y + c * localNormal.z);
}

__host__ __device__ inline float sdBox(float3 p, float3 b) {
    float3 q = make_float3(fabsf(p.x) - b.x, fabsf(p.y) - b.y, fabsf(p.z) - b.z);
    float outside = sqrtf(fmaxf(q.x,0.f)*fmaxf(q.x,0.f) + fmaxf(q.y,0.f)*fmaxf(q.y,0.f) + fmaxf(q.z,0.f)*fmaxf(q.z,0.f));
    return outside + fminf(fmaxf(q.x, fmaxf(q.y, q.z)), 0.0f);
}


struct FractalParams {float3 center; float3 bb; float scale; };

__host__ __device__ float fractalSDF(float3 p0, const void* raw) {
    const FractalParams* f = static_cast<const FractalParams*>(raw);
    float3 rel = p0 - f->center;
    float bound = sdBox(rel, f->bb);

    // evaluate the fractal in shrunk space, rescale the distance afterwards
    float3 local = rel / f->scale + make_float3(1.0f, 0.0f, 0.0f);
    float4 p = make_float4(local.x, local.y, local.z, 1.0f);

    for (int i = 0; i < 8; i++) {
        p.x = glslMod(p.x - 1.0f, 2.0f) - 1.0f;
        p.y = glslMod(p.y - 1.0f, 2.0f) - 1.0f;
        p.z = glslMod(p.z - 1.0f, 2.0f) - 1.0f;

        float dotXYZ = p.x * p.x + p.y * p.y + p.z * p.z;
        float scale = 1.2f / fmaxf(dotXYZ, 1e-12f);

        p.x *= scale;
        p.y *= scale;
        p.z *= scale;
        p.w *= scale;
    }

    float dist = fabsf(p.x / p.w) * 0.25f * f->scale;
    float d = fmaxf(dist, bound);

    return d;
}



#endif