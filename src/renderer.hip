#include <hip/hip_runtime.h>

#include <complex>
#include <gpu_ds.hpp>
#include <geometry.hpp>
#include <iterator>
#include <renderer.hpp>
#include <constants.hpp>
#include <materials.hpp>
#include <intersect.hpp>
#include <acceleration_ds.hpp>
#include <io.hpp>
#include <wavelength.hpp>
#include <light.hpp>
#include <sdf.hpp>

// temp tracking of number of lights in scene (including sun)
// will transfer this to some better place soon
const float number_of_lights = SUN_ENABLED ? 2 : 1;

struct Scene {
    GPUBVHManager manager;
    SDF sdf;
};

// The variables that were locals of traceRadiance in the megakernel. A path now
// spans several kernel launches, so they live in a buffer (one entry per pixel).
struct PathState {
    float4 lamdas;      // hero wavelength (x) + 3 supports, fixed for the whole path
    float4 throughput;
    float4 radiance;
    RNG rng;            // carried across bounces AND samples, like the megakernel's rng
    bool alive;         // false once the path has ended (the megakernel's `break`)
};

struct Renderer {
    unsigned char* d_img;
    Ray* d_rays;        // current ray of every pixel's path
    PathState* d_paths; // everything else that path needs between kernel launches
    Hit* d_hits;
    float3* d_accum; // accumulated radiance for final color calc
    dim3 block, grid;
    int width, height;
    Scene scene;
};

__device__ float3 sampleSphere(RNG& rng)
{
    float z   = 1.0f - 2.0f * rng.next();          // uniform in [-1, 1]
    float r   = sqrtf(fmaxf(0.0f, 1.0f - z * z));
    float phi = TWO_PI * rng.next();       // 2pi times u
    return {r * cosf(phi), r * sinf(phi), z};      // already unit length
}

__device__ bool hitScene(const DeviceBVH& bvh, const Ray& r, Hit& h)
{
    bool found = false;

    float t;
    float3 tri_n;
    uint32_t global_triangle_idx;
    if (rayBVHIntersect(r, bvh, t, tri_n, global_triangle_idx)) {
        found = true;
        h.t = t;
        h.front_face = dot(r.dir, tri_n) < 0.0f;
        h.n = h.front_face ? tri_n : -tri_n;
        h.p = r.origin + t * r.dir; // exact surface point, offsetRayOrigin handles acne when spawning
        h.obj_idx = bvh.getObjectIdx(global_triangle_idx);
        switch (h.obj_idx) {
            case 0:  h.mat = bvh.glass;      break; // spot
            case 1:  h.mat = bvh.lambertian; break; // floor
            case 2:  h.mat = bvh.emissive;      break; // prism
            default: h.mat = bvh.emissive;   break; // light
        }
        h.tri = bvh.tris[global_triangle_idx];
    }

    return found;
}

// nudges a ray start off the surface toward the side dir is heading, so the surface
// it just left lies behind the ray and can't be hit again (works for either sign of n)
__device__ float3 offsetRayOrigin(float3 p, float3 n, float3 dir)
{
    const float RAY_OFFSET = 1e-4f;
    return dot(dir, n) > 0.0f ? p + RAY_OFFSET * n : p - RAY_OFFSET * n;
}


__device__ float skyRadiance(float3 dir, float lamda) {
    float3 d = normalize(dir);
    float s = 0.5f * (d.y + 1.0f);
    float radiance = (1.0f - s) * 1.0f + s * 0.7f;
    return radiance * powf(NORMALIZATION_WAVELENGTH_NM / lamda, 4.0); // 550nm as baseline as human eye
}

__device__ float4 skyRadiance(float3 dir, float4 lambdas) {
    float3 d = normalize(dir);
    float s = 0.5f * (d.y + 1.0f);
    float base_radiance = (1.0f - s) * 1.0f + s * 0.7f;

    base_radiance *= 0.25f;
    // Rayleigh factor for each wavelength: (550nm / lambda)^4
    // 550nm as baseline for human eye
    float4 rayleigh;
    rayleigh.x = powf(NORMALIZATION_WAVELENGTH_NM / lambdas.x, 4.0f);
    rayleigh.y = powf(NORMALIZATION_WAVELENGTH_NM / lambdas.y, 4.0f);
    rayleigh.z = powf(NORMALIZATION_WAVELENGTH_NM / lambdas.z, 4.0f);
    rayleigh.w = powf(NORMALIZATION_WAVELENGTH_NM / lambdas.w, 4.0f);

    // Component-wise multiplication: base_radiance * rayleigh
    return make_float4(
        base_radiance * rayleigh.x,
        base_radiance * rayleigh.y,
        base_radiance * rayleigh.z,
        base_radiance * rayleigh.w
    );
}



// Simple Analytic Approximations to the CIE XYZ Color Matching Functions
// Wyman et al
__device__ float3 evaluateCMF(float lamda) {
    float ln_lamda = logf(lamda);
    float x = 1.065 * expf(-0.5 * powf(((lamda - 595.8) / 33.33), 2)) + 0.366 * expf(-0.5 * powf(((lamda-446.8) / 19.44), 2));
    float y = 1.014 * expf(-0.5 * powf(((ln_lamda - logf(556.3)) / 0.075), 2));
    float z = 1.839 * expf(-0.5 * powf(((ln_lamda - logf(449.8)) / 0.051), 2));

    return {x, y, z};
}

__device__ float cauchy(float lamda) {
    // n(lamda) = A + B / lamda ^ 2 (B and lamda in micrometer)
    // we use magic numbers here since we assume that every glass
    // is just BK7 glass, who cares for now
    return 1.5046 + 0.0042 / powf((lamda / 1000), 2);
}

__device__ float schlick(float cos_t, float eta) {
    float r = powf((1.0-eta) / (1.0+eta), 2);
    return r + (1-r) * powf((1-cos_t), 5);
}

__device__ float3 reflect(float3 dir, float3 normal) {
    return dir - 2.0f * (dot(dir, normal)) * normal;
}

__device__ float3 refract(float3 dir, float3 normal, float eta) {
    // standard opengl refract formula
    float dot_N_I = dot(normal, dir);
    float k = 1.0f - eta * eta * (1.0f - dot_N_I * dot_N_I);
    return eta * dir - (eta * dot_N_I + sqrtf(k)) * normal;
}

__device__ float light_pdf(float3 omega) {
    // If we land inside the sun's disk, meaning a cone spanning about 0.53 degrees
    // of angular diameter (we halve it for the radius and then compute cos(angle)),
    // then we return the density function of the light, which
    // is 1 / (size of sun as seen from Earth measured as area on the unit sphere)
    // often denoted as 1 / OMEGA_sun
    // Where OMEGA_sun = 6.7 * 10^-5 steredian
    if (dot(omega, SUN_DIR) > COS_SUN_RADIUS)
        return ONE_OVER_OMEGA_SUN;
    return 0.0;
}

// one place where the straight shadow ray crosses a glass surface
struct SpecularVertex { float3 p; int obj_idx; bool entering; Triangle tri; };

enum class SeedOutcome { Reached, Blocked };

// seed path Y from the MNEE paper (Sec. 3.1): the glass crossings between x_b and the light
struct SeedPath {
    SpecularVertex v[MAX_SPECULAR_BOUNCES];
    int count = 0;
    SeedOutcome outcome = SeedOutcome::Blocked;
};

// Walks the shadow ray straight toward the light, passing through glass without bending
// the seed only tells the manifold walk which surfaces to solve on
__device__ SeedPath traceSeedPath(Ray shadow_ray, const Light& light, const DeviceBVH& bvh)
{
    SeedPath seed;
    // one hit more than glass crossings, so we still see what lies behind the last allowed one
    for (int i = 0; i <= MAX_SPECULAR_BOUNCES; i++) {
        Hit shadow_hit;
        bool did_hit = hitScene(bvh, shadow_ray, shadow_hit);
        if (reachesLight(light, did_hit, shadow_hit)) {
            seed.outcome = SeedOutcome::Reached;
            return seed;
        }

        // missed the area light, hit something opaque (other lights too), or more glass than the walk can solve
        if (!did_hit || shadow_hit.mat.type != MatType::Dielectric || seed.count == MAX_SPECULAR_BOUNCES) {
            seed.outcome = SeedOutcome::Blocked;
            return seed;
        }

        seed.v[seed.count++] = {shadow_hit.p, shadow_hit.obj_idx, shadow_hit.front_face, shadow_hit.tri};
        shadow_ray.origin = offsetRayOrigin(shadow_hit.p, shadow_hit.n, shadow_ray.dir);
    }
    return seed;
}

// Snell's law error at one glass vertex: how much the generalized half vector leans sideways
// wi and wo point away from the vertex, eta_i/eta_o are of the medium they travel through
__device__ float2 vertexError(float3 normal, float3 wi, float eta_i, float3 wo, float eta_o) {
    float3 half = normalize(eta_i * wi + eta_o * wo);
    float3 s, t;
    tangentFrame(normal, s, t);
    return make_float2(dot(half, s), dot(half, t));
}

// Fills errors[2i] and errors[2i + 1] for every glass vertex i of path
__device__ void getGlassErrors(float ior, float3 x_b, Light light,
                               const SeedPath& path, float errors[MNEE_DIM]) {
    for (int i = 0; i < path.count; i++) {
        const SpecularVertex& v = path.v[i];

        float3 prev = i == 0 ? x_b : path.v[i - 1].p;
        float3 wi = normalize(prev - v.p);
        // the last vertex has no next point, its outgoing arrow is the sun direction itself
        float3 wo = i == path.count - 1 ? lightDirFrom(light, path.v[i].p): normalize(path.v[i + 1].p - v.p);

        // entering: wi travels through air and wo through glass, leaving: the other way round
        float eta_i = v.entering ? 1.0f : ior;
        float eta_o = v.entering ? ior : 1.0f;

        Triangle triangle = v.tri;
        float2 e = vertexError(triangle.normal, wi, eta_i, wo, eta_o);
        errors[2 * i]     = e.x;
        errors[2 * i + 1] = e.y;
    }
}

// J[row][col] = how much errors[row] changes per nudge along col
// Column 2i nudges vertex i along its s, column 2i + 1 along its t 
// what tangentFrame gives at  the vertex's current position, so the Newton step later moves points in the same directions.
__device__ void glassErrorJacobian(float ior, float3 x_b, Light light,
                                   const SeedPath& path, float J[MNEE_DIM][MNEE_DIM], float base_errors[MNEE_DIM]) {

    // nudge the path point, project it back onto its sphere and check the change in errors
    for (int col = 0; col < 2 * path.count; col++) {
        int idx = col / 2;
        SeedPath nudged = path; 
        float3 x = nudged.v[idx].p;

        Triangle triangle = path.v[idx].tri;
        float3 s,t;
        tangentFrame(triangle.normal, s, t);

        float delta = 1e-3f; // just the same constant for everything for now for simplicity
        if(col % 2 == 0) x = x + delta * s;
        else             x = x + delta * t;

        // i dont really care that we could land outside the mesh here
        // trying stuff out
        x = projectOntoPlane(triangle.normal, triangle.a, x); 
        nudged.v[idx].p = x;
        float nudged_errors[MNEE_DIM];

        getGlassErrors(ior, x_b, light, nudged, nudged_errors);

        for(int row = 0; row < 2 * path.count; row++) {
            J[row][col] = (nudged_errors[row] - base_errors[row]) / delta;
        }
    }

}


// does a light reach from to to with nothing in between
__device__ bool segmentReaches(const DeviceBVH& bvh, float3 from, float3 to, int obj_idx)
{
    Ray r = {from, normalize(to - from), false};
    Hit hit;
    if (!hitScene(bvh, r, hit) || hit.obj_idx != obj_idx) return false;
    float3 diff = hit.p - to;
    return dot(diff, diff) < 1e-6f;
}

// __device__ float3 traceRadiance(Ray ray, RNG& rng, const DeviceBVH& bvh)
// {
//     float4 lamdas = sampleHeroWavelength(rng);
//     float4 radiance = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
//     float4 throughput = make_float4(1.0f, 1.0f, 1.0f, 1.0f);

//     const float prev_brdf_density = 1 / TWO_PI; // because we sample a constant hemisphere for bounces this is constant for now
//     for (int depth = 0; depth < 64; depth++) {
//         Hit h;
//         if (!hitScene(bvh, ray, h)) {
//             if(SUN_ENABLED) {
//                 float w = 1;
//                 if (ray.prev_was_diffuse) {
//                     float light_density = light_pdf(ray.dir);
//                     // if light_density = 0, then w = 1 so our radiance doesnt get affected
//                     w = prev_brdf_density / (prev_brdf_density + light_density / number_of_lights);
//                 }
//                 float4 sky_rad = skyRadiance(ray.dir, lamdas);
//                 radiance += throughput * sky_rad * w;
//             }
//             break;
//         }
//         float3 d;
//         // we hit glass
//         if (h.mat->type == MatType::Dielectric) {
//             // when dispersing we let go of the hero wavelength idea
//             // since all different wavelengths take different paths here
//             // we just focus on the hero
//             float ior = cauchy(lamdas.x);
//             // if we hit the front face, we are entering the glass, if not we are leaving the glass
//             // eta = n_from / n_to
//             float eta = h.front_face ? 1.0 / ior : ior;

//             float3  unit = normalize(ray.dir);
//             float cos_t = fminf(dot(-1.0f * unit, h.n), 1.0f);
//             float sin_t = sqrtf(1.0f - cos_t * cos_t);

//             bool tir = eta * sin_t > 1;

//             if(tir || schlick(cos_t, eta) > rng.next()) {
//                 d = reflect(unit, h.n);
//             }
//             else {
//                 d = refract(unit, h.n, eta);
//             }
//             throughput *= h.mat->dielectric.albedo;
//             ray.prev_was_diffuse = false;
//         }
//         // we hit metal
//         else if (h.mat->type == MatType::Metal) {
//             float n = getRefractiveIndex(h.mat->metal.metal, lamdas.x);
//             float k = getExtinctionIndex(h.mat->metal.metal, lamdas.x);
//             float r_0 = (powf(n-1, 2) + powf(k, 2)) / (powf(n+1, 2) + powf(k,2));

//             float3  unit = normalize(ray.dir);
//             float cos_t = fminf(dot(-1.0f * unit, h.n), 1.0f);
//             float reflectance = r_0 + (1-r_0) * powf((1-cos_t), 5);

//             d = reflect(unit, h.n) + (h.mat->metal.roughness * sampleSphere(rng));
//             throughput *= reflectance;
//             ray.prev_was_diffuse = false;
//         }
//         else if (h.mat->type == MatType::Emissive) {
//             float cos_l = dot(h.n, -ray.dir);
//             if (h.front_face) { // only the emitting side
//                 // Convert the mesh's area PDF to solid angle measure for this bounce hit
//                 float pdf_light_sa = h.mat->emissive.pdf_area * (h.t * h.t) / cos_l;
                
//                 // Balance heuristic against the BSDF PDF that sampled this bounce ray
//                 float mis_weight = 1;
//                 if (ray.prev_was_diffuse) {
//                     mis_weight = prev_brdf_density / (prev_brdf_density + pdf_light_sa / number_of_lights);
//                 }
                
//                 radiance += throughput * emittedRadiance(h.mat->emissive, lamdas) * mis_weight;  
//             }
//             break;
//         }
//         // we hit other materials
//         else {
//             Light light = randomLight(rng, number_of_lights, bvh);
//             float3 l = lightDirFrom(light, h.p);
//             Ray light_block_ray = {offsetRayOrigin(h.p, h.n, l), l, false};
//             float n_dot_l = dot(l, h.n);
//             SeedPath seed = traceSeedPath(light_block_ray, light, bvh);
//             bool reached = seed.outcome == SeedOutcome::Reached;

//             // nothing in the way: regular NEE
//             if (reached && seed.count == 0 && n_dot_l > 0) {
//                 float pdf_light_sa = lightPdfSolidAngle(light, h.p);
//                 if (pdf_light_sa > 0.0f) { // 0 = we see the back of an area light
//                     float mis_weight = 1.0f / (pdf_light_sa / number_of_lights + prev_brdf_density);

//                     radiance += throughput
//                               * (h.mat->lambertian.albedo / PI)
//                               * lightRadiance(light, lamdas)
//                               * n_dot_l
//                               * mis_weight;
//                 }
//             }
//             // only glass, we do MNEE seed.v[0 .. seed.count) is the straight line seed
//             else if (reached && seed.count > 1) {
//                 float ior = cauchy(lamdas.x);
//                 SeedPath path = seed; // the walk along points, seed is starting guess
//                 bool converged = false;
//                 float errors[MNEE_DIM] = {};

//                 // Newton loop
//                 for(int i = 0; i < MNEE_MAX_ITERATIONS; i++) {
//                     getGlassErrors(ior, h.p, light, path, errors);
//                     bool done = true;
//                     for(int j = 0; j < 2 * path.count; j++) {
//                         if(fabsf(errors[j]) > MNEE_TOLERANCE) {
//                             done = false;
//                             break;
//                         }
//                     }
//                     if(done) {
//                         converged = true;
//                         break;
//                     }
                
//                     float J[MNEE_DIM][MNEE_DIM] = {};
//                     glassErrorJacobian(ior, h.p, light, path, J, errors);
//                     float step[MNEE_DIM] = {};

//                     float flipped[MNEE_DIM] = {};
//                     for (int e = 0; e < MNEE_DIM; e++) {
//                         flipped[e] = -errors[e];
//                     }
//                     if(!solve4(J, flipped, 2 * path.count, step)) break;

//                     for(int p = 0; p < path.count; p++) {
//                         Triangle triangle = path.v[p].tri;
//                         float3 s,t;
//                         tangentFrame(triangle.normal, s, t);
//                         float3 adjusted = path.v[p].p + step[2*p] * s + step[2*p + 1] * t;
//                         path.v[p].p = projectOntoPlane(triangle.normal, triangle.a, adjusted);
//                     }

//                 }

//                 if(converged) {
//                     const float3 x1 = path.v[0].p;
//                     const float3 x2 = path.v[1].p;
//                     const float3 n1 = path.v[0].tri.normal;
//                     const float3 n2 = path.v[1].tri.normal;

//                     // light really arrives along x_b to x1, not along l
//                     float3 to_x1 = normalize(x1 - h.p);
//                     float cos_b = dot(to_x1, h.n);

//                     // the bent path must exist in the scene so ground hit to x1, x1 to x2, and x2 to the light    
//                     bool valid = cos_b > 0
//                         && segmentReaches(bvh, offsetRayOrigin(h.p, h.n, to_x1), x1, path.v[0].obj_idx)
//                         && segmentReaches(bvh, offsetRayOrigin(x1, n1, x2 - x1), x2, path.v[1].obj_idx);

//                     float3 x2_to_l;
//                         if(light.kind == LightType::Area) {
//                             x2_to_l = light.area.p - x2;
//                         } else {
//                             x2_to_l = l; // sun light just dir towards the sun
//                         }

//                     Hit escape_hit;
//                     bool did_hit = hitScene(bvh, Ray{offsetRayOrigin(x2, n2, x2_to_l), x2_to_l, false}, escape_hit);
//                     valid = valid && reachesLight(light, did_hit, escape_hit); 

//                     if (valid) {
//                         // Fresnel transmission at each glass point
//                         // schlick's r0 is the same for ior and 1/ior, so the ratio direction doesn't matter.
//                         float T1 = 1.0f - schlick(fabsf(dot(-1.0f * to_x1, n1)), ior);
//                         float T2 = 1.0f - schlick(fabsf(dot(normalize(x2_to_l), n2)), ior);

//                         Light l_u, l_v;
//                         float delta = 1e-3f;
//                         shiftLight(light, l_u, l_v, delta);
//                         // same points, tilted sun: only the last vertex's two errors become non-zero
//                         float errors_l_u[MNEE_DIM], errors_l_v[MNEE_DIM] = {};
//                         getGlassErrors(ior, h.p, l_u, path, errors_l_u);
//                         getGlassErrors(ior, h.p, l_v, path, errors_l_v);

//                         float J[MNEE_DIM][MNEE_DIM] = {};
//                         glassErrorJacobian(ior, h.p, light, path, J, errors);

//                         float rhs[MNEE_DIM] = {};
//                         for(int i = 0; i < MNEE_DIM; i++)
//                             rhs[i] = -(errors_l_u[i] - errors[i]) / delta;

//                         float dX_u[MNEE_DIM];
//                         solve4(J, rhs, 2*path.count, dX_u);

//                         for(int i = 0; i < MNEE_DIM; i++)
//                             rhs[i] = -(errors_l_v[i] - errors[i]) / delta;

//                         float dX_v[MNEE_DIM];
//                         solve4(J, rhs, 2*path.count, dX_v);

//                         float M[2][2] = {{dX_u[0], dX_v[0]}, {dX_u[1], dX_v[1]}};

//                         float G = fabsf(M[0][0] * M[1][1] - M[0][1]*M[1][0]) * 
//                                     fabsf(dot(n1, -to_x1)) 
//                                     / dot(x1 - h.p, x1 - h.p);

//                         // the walk used the hero wavelength's ior, so only that lane can use this path
//                         float light_rad = lightRadiance(light, lamdas.x);
//                         radiance.x += 4.0f * throughput.x
//                                     * (h.mat->lambertian.albedo / PI)
//                                     * light_rad
//                                     * cos_b * T1 * T2 * G
//                                     / (light.pdf / number_of_lights);
//                     }
//                 }
//             }
//             // otherwise x_b is in shadow
//             d = sampleSphere(rng);
//             if (dot(d, h.n) < 0.0f) d = -1.0f * d;
//             throughput *= 2.0f * h.mat->lambertian.albedo * dot(d, h.n);
//             ray.prev_was_diffuse = true;
//         }

//         ray.origin = offsetRayOrigin(h.p, h.n, d);
//         ray.dir    = d;
//     }
//     // convert accumulated 4-lane radiance to CIE XYZ at the end
//     constexpr float CIE_Y_INTEGRAL = 106.856895f;
//     const float spectral_norm = 1.0f / (4.0f * UNIFORM_DENSITY * CIE_Y_INTEGRAL);
    
//     float3 cmf0 = evaluateCMF(lamdas.x);
//     float3 cmf1 = evaluateCMF(lamdas.y);
//     float3 cmf2 = evaluateCMF(lamdas.z);
//     float3 cmf3 = evaluateCMF(lamdas.w);

//     // Sum all 4 spectral contributions into the XYZ accumulator
//     float3 xyz = spectral_norm * 
//                 (radiance.x * cmf0 + 
//                 radiance.y * cmf1 + 
//                 radiance.z * cmf2 + 
//                 radiance.w * cmf3);

//     return xyz; // returns linear CIE XYZ
// }

__device__ float clamp(float d, float min, float max) {
  const float t = d < min ? min : d;
  return t > max ? max : t;
}

// __global__ void scene(unsigned char* img, int width, int height, DeviceBVH bvh, int spp) {
//     int px = blockIdx.x * blockDim.x + threadIdx.x;
//     int py = blockIdx.y * blockDim.y + threadIdx.y;
//     if (px >= width || py >= height) return;

//     RNG rng{ uint32_t(py) * uint32_t(width) + uint32_t(px) };

//     float aspect = float(width) / float(height);
//     float3 sum = {0.0f, 0.0f, 0.0f};
//     const float3 worldUp = {0.0f, 1.0f, 0.0f};

//     const float3 targetPos = {0.0f, 0.0f, 0.0f};
//     const float3 cameraPos = {0.0f, 0.0f, -2.0f};

//     const float3 forward = normalize(targetPos - cameraPos);
//     const float3 right = normalize(cross(forward, worldUp));
//     const float3 up = cross(right, forward);

//     for (int s = 0; s < spp; ++s) {
//         float u = (px + rng.next()) / float(width);   // + jitter
//         float v = (py + rng.next()) / float(height);
//         Ray ray;
//         ray.origin = cameraPos;
//         ray.dir    = (u - 0.5f) * 2.0f * aspect * right + (0.5f - v) * 2.0f * up + forward;
//         sum = sum + traceRadiance(ray, rng, bvh);
//     }

//     float3 avg_xyz = sum / float(spp);

//     float3 rgb = XYZ_to_sRGB(avg_xyz);

//     int idx = 3 * (py * width + px);
//     img[idx + 0] = (unsigned char)(255.999f * clamp(rgb.x, 0.0, 1.0));
//     img[idx + 1] = (unsigned char)(255.999f * clamp(rgb.y, 0.0, 1.0));
//     img[idx + 2] = (unsigned char)(255.999f * clamp(rgb.z, 0.0, 1.0));
// }

__global__ void accumulateRadiance(PathState* paths, float3* accum, int width, int height) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= width || py >= height) return;

    int idx = py * width + px;
    PathState path = paths[idx];
    float4 lamdas = path.lamdas;
    float4 radiance = path.radiance;
       
    constexpr float CIE_Y_INTEGRAL = 106.856895f;
    const float spectral_norm = 1.0f / (4.0f * UNIFORM_DENSITY * CIE_Y_INTEGRAL);
    
    float3 cmf0 = evaluateCMF(lamdas.x);
    float3 cmf1 = evaluateCMF(lamdas.y);
    float3 cmf2 = evaluateCMF(lamdas.z);
    float3 cmf3 = evaluateCMF(lamdas.w);

    // Sum all 4 spectral contributions into the XYZ accumulator
    float3 xyz = spectral_norm * 
                (radiance.x * cmf0 + 
                radiance.y * cmf1 + 
                radiance.z * cmf2 + 
                radiance.w * cmf3);

    accum[idx] = accum[idx] + xyz;
}


__global__ void shadeAndBounce(Ray* rays, PathState* paths, Hit* hits, DeviceBVH bvh, int width, int height) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= width || py >= height) return;

    int idx = py * width + px;
    if (!paths[idx].alive) return; 

    Hit h = hits[idx];
    Ray ray = rays[idx];
    PathState path = paths[idx];

    RNG rng = path.rng;

    float4 lamdas = path.lamdas;
    float4 throughput = path.throughput;
    float4 radiance = path.radiance;
    const float prev_brdf_density = 1 / TWO_PI; // because we sample a constant hemisphere for bounces this is constant for now

    if (h.obj_idx == -1) {
        if(SUN_ENABLED) {
            float w = 1;
            if (ray.prev_was_diffuse) {
                float light_density = light_pdf(ray.dir);
                // if light_density = 0, then w = 1 so our radiance doesnt get affected
                w = prev_brdf_density / (prev_brdf_density + light_density / number_of_lights);
            }
            float4 sky_rad = skyRadiance(ray.dir, lamdas);
            radiance += throughput * sky_rad * w;
        }
        path.radiance = radiance;
        path.rng = rng;
        path.alive = false; // escaped -> dead
        paths[idx] = path;
        return;
    }

    float3 d;
    // we hit glass
    if (h.mat.type == MatType::Dielectric) {
        // when dispersing we let go of the hero wavelength idea
        // since all different wavelengths take different paths here
        // we just focus on the hero
        float ior = cauchy(lamdas.x);
        // if we hit the front face, we are entering the glass, if not we are leaving the glass
        // eta = n_from / n_to
        float eta = h.front_face ? 1.0 / ior : ior;

        float3  unit = normalize(ray.dir);
        float cos_t = fminf(dot(-1.0f * unit, h.n), 1.0f);
        float sin_t = sqrtf(1.0f - cos_t * cos_t);

        bool tir = eta * sin_t > 1;

        if(tir || schlick(cos_t, eta) > rng.next()) {
            d = reflect(unit, h.n);
        }
        else {
            d = refract(unit, h.n, eta);
        }
        throughput *= h.mat.dielectric.albedo;
        ray.prev_was_diffuse = false;
    }
    // we hit metal
    else if (h.mat.type == MatType::Metal) {
        float n = getRefractiveIndex(h.mat.metal.metal, lamdas.x);
        float k = getExtinctionIndex(h.mat.metal.metal, lamdas.x);
        float r_0 = (powf(n-1, 2) + powf(k, 2)) / (powf(n+1, 2) + powf(k,2));

        float3  unit = normalize(ray.dir);
        float cos_t = fminf(dot(-1.0f * unit, h.n), 1.0f);
        float reflectance = r_0 + (1-r_0) * powf((1-cos_t), 5);

        d = reflect(unit, h.n) + (h.mat.metal.roughness * sampleSphere(rng));
        throughput *= reflectance;
        ray.prev_was_diffuse = false;
    }
    else if (h.mat.type == MatType::Emissive) {
        float cos_l = dot(h.n, -ray.dir);
        if (h.front_face) { // only the emitting side
            // Convert the mesh's area PDF to solid angle measure for this bounce hit
            float pdf_light_sa = h.mat.emissive.pdf_area * (h.t * h.t) / cos_l;
            
            // Balance heuristic against the BSDF PDF that sampled this bounce ray
            float mis_weight = 1;
            if (ray.prev_was_diffuse) {
                mis_weight = prev_brdf_density / (prev_brdf_density + pdf_light_sa / number_of_lights);
            }
            
            radiance += throughput * emittedRadiance(h.mat.emissive, lamdas) * mis_weight;  
        }
        path.radiance = radiance;
        path.rng = rng;
        path.alive = false;
        paths[idx] = path;
        return;
    }
    // we hit other materials
    else {
        Light light = randomLight(rng, number_of_lights, bvh);
        float3 l = lightDirFrom(light, h.p);
        Ray light_block_ray = {offsetRayOrigin(h.p, h.n, l), l, false};
        float n_dot_l = dot(l, h.n);
        SeedPath seed = traceSeedPath(light_block_ray, light, bvh);
        bool reached = seed.outcome == SeedOutcome::Reached;

        // nothing in the way: regular NEE
        if (reached && seed.count == 0 && n_dot_l > 0) {
            float pdf_light_sa = lightPdfSolidAngle(light, h.p);
            if (pdf_light_sa > 0.0f) { // 0 = we see the back of an area light
                float mis_weight = 1.0f / (pdf_light_sa / number_of_lights + prev_brdf_density);

                radiance += throughput
                            * (h.mat.lambertian.albedo / PI)
                            * lightRadiance(light, lamdas)
                            * n_dot_l
                            * mis_weight;
            }
        }
        // only glass, we do MNEE seed.v[0 .. seed.count) is the straight line seed
        else if (reached && seed.count > 1) {
            float ior = cauchy(lamdas.x);
            SeedPath path = seed; // the walk along points, seed is starting guess
            bool converged = false;
            float errors[MNEE_DIM] = {};

            // Newton loop
            for(int i = 0; i < MNEE_MAX_ITERATIONS; i++) {
                getGlassErrors(ior, h.p, light, path, errors);
                bool done = true;
                for(int j = 0; j < 2 * path.count; j++) {
                    if(fabsf(errors[j]) > MNEE_TOLERANCE) {
                        done = false;
                        break;
                    }
                }
                if(done) {
                    converged = true;
                    break;
                }
            
                float J[MNEE_DIM][MNEE_DIM] = {};
                glassErrorJacobian(ior, h.p, light, path, J, errors);
                float step[MNEE_DIM] = {};

                float flipped[MNEE_DIM] = {};
                for (int e = 0; e < MNEE_DIM; e++) {
                    flipped[e] = -errors[e];
                }
                if(!solve4(J, flipped, 2 * path.count, step)) break;

                for(int p = 0; p < path.count; p++) {
                    Triangle triangle = path.v[p].tri;
                    float3 s,t;
                    tangentFrame(triangle.normal, s, t);
                    float3 adjusted = path.v[p].p + step[2*p] * s + step[2*p + 1] * t;
                    path.v[p].p = projectOntoPlane(triangle.normal, triangle.a, adjusted);
                }

            }

            if(converged) {
                const float3 x1 = path.v[0].p;
                const float3 x2 = path.v[1].p;
                const float3 n1 = path.v[0].tri.normal;
                const float3 n2 = path.v[1].tri.normal;

                // light really arrives along x_b to x1, not along l
                float3 to_x1 = normalize(x1 - h.p);
                float cos_b = dot(to_x1, h.n);

                // the bent path must exist in the scene so ground hit to x1, x1 to x2, and x2 to the light    
                bool valid = cos_b > 0
                    && segmentReaches(bvh, offsetRayOrigin(h.p, h.n, to_x1), x1, path.v[0].obj_idx)
                    && segmentReaches(bvh, offsetRayOrigin(x1, n1, x2 - x1), x2, path.v[1].obj_idx);

                float3 x2_to_l;
                    if(light.kind == LightType::Area) {
                        x2_to_l = light.area.p - x2;
                    } else {
                        x2_to_l = l; // sun light just dir towards the sun
                    }

                Hit escape_hit;
                bool did_hit = hitScene(bvh, Ray{offsetRayOrigin(x2, n2, x2_to_l), x2_to_l, false}, escape_hit);
                valid = valid && reachesLight(light, did_hit, escape_hit); 

                if (valid) {
                    // Fresnel transmission at each glass point
                    // schlick's r0 is the same for ior and 1/ior, so the ratio direction doesn't matter.
                    float T1 = 1.0f - schlick(fabsf(dot(-1.0f * to_x1, n1)), ior);
                    float T2 = 1.0f - schlick(fabsf(dot(normalize(x2_to_l), n2)), ior);

                    Light l_u, l_v;
                    float delta = 1e-3f;
                    shiftLight(light, l_u, l_v, delta);
                    // same points, tilted sun: only the last vertex's two errors become non-zero
                    float errors_l_u[MNEE_DIM], errors_l_v[MNEE_DIM] = {};
                    getGlassErrors(ior, h.p, l_u, path, errors_l_u);
                    getGlassErrors(ior, h.p, l_v, path, errors_l_v);

                    float J[MNEE_DIM][MNEE_DIM] = {};
                    glassErrorJacobian(ior, h.p, light, path, J, errors);

                    float rhs[MNEE_DIM] = {};
                    for(int i = 0; i < MNEE_DIM; i++)
                        rhs[i] = -(errors_l_u[i] - errors[i]) / delta;

                    float dX_u[MNEE_DIM];
                    solve4(J, rhs, 2*path.count, dX_u);

                    for(int i = 0; i < MNEE_DIM; i++)
                        rhs[i] = -(errors_l_v[i] - errors[i]) / delta;

                    float dX_v[MNEE_DIM];
                    solve4(J, rhs, 2*path.count, dX_v);

                    float M[2][2] = {{dX_u[0], dX_v[0]}, {dX_u[1], dX_v[1]}};

                    float G = fabsf(M[0][0] * M[1][1] - M[0][1]*M[1][0]) * 
                                fabsf(dot(n1, -to_x1)) 
                                / dot(x1 - h.p, x1 - h.p);

                    // the walk used the hero wavelength's ior, so only that lane can use this path
                    float light_rad = lightRadiance(light, lamdas.x);
                    radiance.x += 4.0f * throughput.x
                                * (h.mat.lambertian.albedo / PI)
                                * light_rad
                                * cos_b * T1 * T2 * G
                                / (light.pdf / number_of_lights);
                }
            }
        }
        // otherwise x_b is in shadow
        d = sampleSphere(rng);
        if (dot(d, h.n) < 0.0f) d = -1.0f * d;
        throughput *= 2.0f * h.mat.lambertian.albedo * dot(d, h.n);
        ray.prev_was_diffuse = true;
    }

    ray.origin = offsetRayOrigin(h.p, h.n, d);
    ray.dir    = d;

    rays[idx] = ray;

    path.rng = rng;
    path.radiance = radiance;
    path.throughput = throughput;
    path.lamdas = lamdas;

    paths[idx] = path;
}

__global__ void intersectMeshes(const Ray* rays, const PathState* paths, Hit* hits,
                                DeviceBVH bvh, int width, int height) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= width || py >= height) return;

    int idx = py * width + px;
    if (!paths[idx].alive) return;   // path already ended, nothing to trace

    Hit h;
    if (!hitScene(bvh, rays[idx], h)) h.obj_idx = -1; // missed
    hits[idx] = h;
}


__global__ void generatePrimaryRays(Ray* rays, PathState* paths, int width, int height, int sampleIdx) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= width || py >= height) return;

    int idx = py * width + px;

    // seed once, later kernels must store their advanced rng back into paths[idx].rng
    RNG rng = sampleIdx == 0 ? RNG{ uint32_t(idx) } : paths[idx].rng;

    float aspect = float(width) / float(height);
    const float3 worldUp = {0.0f, 1.0f, 0.0f};

    const float3 targetPos = {0.0f, 0.0f, 0.0f};
    const float3 cameraPos = {0.0f, 0.0f, -2.0f};

    const float3 forward = normalize(targetPos - cameraPos);
    const float3 right = normalize(cross(forward, worldUp));
    const float3 up = cross(right, forward);

    float u = (px + rng.next()) / float(width); 
    float v = (py + rng.next()) / float(height);
    Ray ray;
    ray.origin = cameraPos;
    ray.dir    = (u - 0.5f) * 2.0f * aspect * right + (0.5f - v) * 2.0f * up + forward;

    PathState path;
    path.lamdas     = sampleHeroWavelength(rng);
    path.radiance   = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    path.throughput = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    path.rng        = rng;
    path.alive      = true;

    rays[idx]  = ray;
    paths[idx] = path;
}

__global__ void createImage(unsigned char* img, float3* accum, int width, int height, int spp) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= width || py >= height) return;

    int idx = py * width + px;
    float3 avg_xyz = accum[idx] / float(spp);

    float3 rgb = XYZ_to_sRGB(avg_xyz);

    int out = 3 * idx; // byte offset, for img
    img[out + 0] = (unsigned char)(255.999f * clamp(rgb.x, 0.0, 1.0));
    img[out + 1] = (unsigned char)(255.999f * clamp(rgb.y, 0.0, 1.0));
    img[out + 2] = (unsigned char)(255.999f * clamp(rgb.z, 0.0, 1.0));
}

void build_bvh(Renderer* r) {
    std::vector<Triangle> mesh = loadObj("data/glass.obj");
    std::vector<uint32_t> indexBoundaries = {0};
    indexBoundaries.push_back(mesh.size());

    std::vector<Triangle> floor = loadObj("data/floor.obj");
    std::vector<Triangle> combined = mesh;
    combined.insert(combined.end(), floor.begin(), floor.end());
    indexBoundaries.push_back(combined.size());

    std::vector<Triangle> light = loadObj("data/light.obj");
    combined.insert(combined.end(), light.begin(), light.end());
    indexBoundaries.push_back(combined.size());

    BVH bvh;
    bvh.tris = combined;
    bvh.build();
    r->scene.manager.upload(bvh, indexBoundaries);
}

Renderer* renderer_create(int w, int h) {
    Renderer* r = new Renderer{};
    r->width = w; r->height = h;
    r->block = dim3(BLOCK_SIZE, BLOCK_SIZE);
    r->grid  = dim3((w + BLOCK_SIZE-1) / BLOCK_SIZE, (h + BLOCK_SIZE-1) / BLOCK_SIZE);
    HIP_CHECK(hipMalloc(&r->d_img, size_t(w) * h * 3));
    HIP_CHECK(hipMalloc(&r->d_rays,  size_t(w) * h * sizeof(Ray)));
    HIP_CHECK(hipMalloc(&r->d_paths, size_t(w) * h * sizeof(PathState)));
    HIP_CHECK(hipMalloc(&r->d_hits, size_t(w) * h * sizeof(Hit)));
    HIP_CHECK(hipMalloc(&r->d_accum, size_t(w) * h * sizeof(float3)));
    r->scene.sdf.upload<sdTorus, normalTorus>(TorusParams{2.5f, 0.5f});
    return r;
}

void renderer_destroy(Renderer* r) {
    HIP_CHECK(hipFree(r->d_img));
    HIP_CHECK(hipFree(r->d_rays));
    HIP_CHECK(hipFree(r->d_paths));
    HIP_CHECK(hipFree(r->d_hits));
    HIP_CHECK(hipFree(r->d_accum))
    delete r;
}

// void render(Renderer* r, std::vector<unsigned char> &pixels) {
//     hipLaunchKernelGGL(scene, r->grid, r->block, 0, 0, r->d_img, r->width, r->height, r->scene.manager.bvh, SPP);
//     HIP_CHECK(hipGetLastError());
//     HIP_CHECK(hipDeviceSynchronize());
//     HIP_CHECK(hipMemcpy(pixels.data(), r->d_img, pixels.size(), hipMemcpyDeviceToHost));
// }


void render(Renderer* r, std::vector<unsigned char> &pixels) {
    HIP_CHECK(hipMemset(r->d_accum, 0, size_t(r->width) * r->height * sizeof(float3)));
    for (int s = 0; s < SPP; s++) {
        // fresh camera ray + path state per pixel
        hipLaunchKernelGGL(generatePrimaryRays, r->grid, r->block, 0, 0,
            r->d_rays, r->d_paths, r->width, r->height, s);

        for (int bounce = 0; bounce < MAX_DEPTH; bounce++) {
            // intersect triangle
            hipLaunchKernelGGL(intersectMeshes, r->grid, r->block, 0, 0,
                r->d_rays, r->d_paths, r->d_hits, r->scene.manager.bvh, r->width, r->height);

            // TODO intersect SDF

            // shade and bounce __global__ void shadeAndBounce(Ray* rays, const PathState* paths, Hit* hits, const DeviceBVH& bvh) {
            hipLaunchKernelGGL(shadeAndBounce, r->grid, r->block, 0, 0,
                r->d_rays, r->d_paths, r->d_hits, r->scene.manager.bvh, r->width, r->height);
        }

        // add this sample's radiance (as XYZ) into the sum buffer
        hipLaunchKernelGGL(accumulateRadiance, r->grid, r->block, 0, 0,
            r->d_paths, r->d_accum, r->width, r->height);
    }

    //  launch a kernel that turns sum / SPP into sRGB and writes d_img
    hipLaunchKernelGGL(createImage, r->grid, r->block, 0, 0,
        r->d_img, r->d_accum, r->width, r->height, SPP);

    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(pixels.data(), r->d_img, pixels.size(), hipMemcpyDeviceToHost));
}
