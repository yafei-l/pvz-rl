// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include <fstream>
#include <utility>
#include <chrono>
#include <cstdint>

namespace PvzRl::V171
{
struct Tag
{
    unsigned actor = 0;
    int source = -1;
    int renderOrder = 0;
    int animation = -1;
    const char* track = "";
    bool operator==(const Tag&) const = default;
};
inline Tag current;
inline const Tag* triangleTags = nullptr;
inline std::ofstream layers;
inline std::ofstream referenceLayers;
inline bool compactAtlas = false;
inline bool compareAtlas = false;
using CaptureClock = std::chrono::steady_clock;
inline double replaySeconds = 0, readbackSeconds = 0, writeLayersSeconds = 0;
inline double drawSeconds = 0, rgbSeconds = 0;
inline std::uint64_t atlasBytes = 0;
inline bool active = false;
inline bool failed = false;
inline bool seenActor = false;
inline bool verifyPixels = false;
inline int fixtureFog = 0;
std::string RandomState();

struct Scope
{
    Tag previous;
    explicit Scope(Tag next) : previous(current) { if (active) current = next; }
    ~Scope() { if (active) current = previous; }
};

struct TriangleScope
{
    const Tag* previous;
    explicit TriangleScope(const Tag* tags) : previous(triangleTags) { triangleTags = tags; }
    ~TriangleScope() { triangleTags = previous; }
};
}
