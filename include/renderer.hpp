#ifndef RENDERER_HPP
#define RENDERER_HPP

#include <vector>

struct Scene;
struct Renderer;

Renderer* renderer_create(int w, int h);
void renderer_destroy(Renderer* r);

void build_bvh(Renderer* r);

void render(Renderer* r, std::vector<unsigned char> &pixels);          // split version (in progress)
void renderMegakernel(Renderer* r, std::vector<unsigned char> &pixels); // original single kernel

#endif
