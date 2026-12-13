#include <hip/hip_runtime.h>
#include <geometry.hpp>

// Helper kernel to grab device function pointers into host memory
template <auto EvalFunc, auto NormalFunc = nullptr>
__global__ void fetchDeviceFnPtrsKernel(
    float  (**outEval)(float3, const void*),
    float3 (**outNormal)(float3, const void*)
) {
    *outEval   = EvalFunc;
    *outNormal = NormalFunc;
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
    template <auto EvalFunc, auto NormalFunc, typename Params>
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


// ## SDFs here ### //

struct TorusParams { float majorR; float minorR; };

// SDF and Normal function courtesy of Inigo Quilez
__host__ __device__ float sdTorus( float3 p, const void* raw)
{
    // this function is normally for a torus on the XZ plane so this
    // is just a quick and dirty swizzle for testing
    const float y = p.y;
    p.y = p.z;
    p.z = y; 
    
    float majorR = static_cast<const TorusParams*>(raw)->majorR;
    float minorR = static_cast<const TorusParams*>(raw)->minorR;
    float2 q = float2(hypotf(p.x, p.z)-majorR, minorR);
    return hypotf(q.x, q.y)-minorR;
}

__host__ __device__ float3 normalTorus( float3 pos, const void* raw)
{
    float majorR = static_cast<const TorusParams*>(raw)->majorR;
    float minorR = static_cast<const TorusParams*>(raw)->minorR;
    return normalize( pos*(dot(pos,pos)-minorR * minorR - majorR * majorR * float3(1.0,1.0,-1.0)));
}