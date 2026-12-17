#ifndef RAYMARCHING_HPP
#define RAYMARCHING_HPP

#include "hip/hip_runtime.h"
#include "sdf.hpp"
#include "geometry.hpp"

__device__ bool hitScene(SDF sdf, Ray ray, Hit& h) {
    float t = 2.0f * SURFACE_EPSILON; // so ray leaving an SDF surface doesnt hit it again
    bool hit = false;

    float3 p; // point of intersection
    for (int i = 0; i < RAYMARCHING_DEPTH; i++) {
        p = ray.origin + ray.dir * t;
        float distance = sdf(p);
        if (distance < SURFACE_EPSILON) {
            hit = true;
            break;
        }
        t += distance;
        if (t > TOO_FAR_AWAY) break;
    }

    if(hit) {
        float3 normal = sdf.normal(p);
        h.t = t;
        h.front_face = dot(ray.dir, normal) < 0.0f;
        h.n = h.front_face ? normal : -normal;
        h.p = p;
        h.obj_idx = 1;
        h.mat = make_lambertian(0.9); //todo make this better
        return true;
    }

    return false;
}

#endif