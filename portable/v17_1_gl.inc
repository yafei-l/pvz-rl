// SPDX-License-Identifier: LGPL-3.0-or-later
// Included in the pinned GL renderer after GfxApplyState.
namespace
{
GLint gLayerMode;

void CaptureLayers(bool compact)
{
    using namespace PvzRl::V171;
    if (!active || failed) return;
    const auto replayStart = CaptureClock::now();
    const double ioBefore = readbackSeconds + writeLayersSeconds;
    const auto relevant = [](const Tag& tag) { return tag.actor != 0 || tag.animation != -1 || tag.source == 13; };
    std::vector<GfxDrawCommand> layersToDraw;
    for (const auto& command : gDrawCommands)
    {
        int first = command.first;
        const int end = command.first + command.count;
        while (first < end)
        {
            const auto tag = gVertexTags[first];
            const int increment = command.mode == GL_TRIANGLES ? 3 : command.count;
            int next = first + increment;
            while (next < end && gVertexTags[next] == tag) next += increment;
            layersToDraw.push_back({command.mode, first, next-first, command.state});
            first = next;
        }
    }
    if (!seenActor && !std::any_of(layersToDraw.begin(), layersToDraw.end(), [&](const auto& command) {
        return relevant(gVertexTags[command.first]);
    })) return;

    GLint destination, viewport[4], texture;
    GLfloat clear[4];
    GLint oldBlend[4];
    glGetIntegerv(GL_BLEND_SRC_RGB, &oldBlend[0]);
    glGetIntegerv(GL_BLEND_DST_RGB, &oldBlend[1]);
    glGetIntegerv(GL_BLEND_SRC_ALPHA, &oldBlend[2]);
    glGetIntegerv(GL_BLEND_DST_ALPHA, &oldBlend[3]);
    const auto savedAppliedState = gAppliedState;
    const bool savedStateValid = gAppliedStateValid, savedTextureValid = gAppliedTextureValid;
    glGetIntegerv(GL_FRAMEBUFFER_BINDING, &destination);
    glGetIntegerv(GL_VIEWPORT, viewport);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &texture);
    glGetFloatv(GL_COLOR_CLEAR_VALUE, clear);
    if (viewport[2] != 800 || viewport[3] != 600 || glIsEnabled(GL_SCISSOR_TEST))
    {
        failed = true;
        return;
    }
    std::vector<unsigned char> rgbBefore, rgbAfter;
    if (verifyPixels)
    {
        rgbBefore.resize(800 * 600 * 4);
        rgbAfter.resize(rgbBefore.size());
        glReadPixels(viewport[0], viewport[1], 800, 600, GL_RGBA, GL_UNSIGNED_BYTE, rgbBefore.data());
    }

    constexpr int atlasSize = 2048;
    GLuint target, framebuffer;
    glGenTextures(1, &target);
    glBindTexture(GL_TEXTURE_2D, target);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    constexpr GLenum red = 0x1903; // GL_RED and GL_R8 are absent from the pinned GL header.
    constexpr GLint red8 = 0x8229;
    const GLenum format = compact ? red : GL_RGBA;
    const int components = compact ? 1 : 4;
    glTexImage2D(GL_TEXTURE_2D, 0, compact ? red8 : GL_RGBA, atlasSize, atlasSize, 0, format, GL_UNSIGNED_BYTE, nullptr);
    glGenFramebuffers(1, &framebuffer);
    glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, target, 0);
    failed = glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE;
    glViewport(0, 0, 800, 600);
    glEnable(GL_SCISSOR_TEST);
    glClearColor(0, 0, 0, 0);
    gAppliedStateValid = gAppliedTextureValid = false;

    std::vector<unsigned char> pixels;
    std::vector<char> alpha;
    struct Tile { Tag tag; int mode, left, top, width, height, x, y; };
    std::vector<Tile> jobs;
    int atlasX = 0, atlasY = 0, shelf = 0, usedWidth = 0;
    const auto readAtlas = [&]() {
        if (jobs.empty()) return;
        pixels.resize(size_t(usedWidth) * (atlasY + shelf) * components);
        const auto readStart = CaptureClock::now();
        GLint alignment = 4;
        if (compact)
        {
            glGetIntegerv(GL_PACK_ALIGNMENT, &alignment);
            glPixelStorei(GL_PACK_ALIGNMENT, 1);
        }
        glReadPixels(0, 0, usedWidth, atlasY + shelf, format, GL_UNSIGNED_BYTE, pixels.data());
        if (compact) glPixelStorei(GL_PACK_ALIGNMENT, alignment);
        readbackSeconds += std::chrono::duration<double>(CaptureClock::now() - readStart).count();
        atlasBytes += pixels.size();
        const auto writeStart = CaptureClock::now();
        for (const auto& j : jobs)
        {
            const auto length = static_cast<int32_t>(strlen(j.tag.track));
            const int32_t header[] = {static_cast<int32_t>(j.tag.actor), j.tag.source, j.tag.renderOrder,
                j.tag.animation, j.mode, j.left, j.top, j.width, j.height, length};
            layers.write(reinterpret_cast<const char*>(header), sizeof(header));
            layers.write(j.tag.track, length);
            if (compact)
            {
                for (int y = 0; y < j.height; ++y)
                    layers.write(reinterpret_cast<const char*>(pixels.data() + (j.y+j.height-1-y)*usedWidth+j.x), j.width);
            }
            else
            {
                alpha.resize(size_t(j.width) * j.height);
                for (int y = 0; y < j.height; ++y)
                    for (int x = 0; x < j.width; ++x)
                        alpha[y*j.width+x] = static_cast<char>(pixels[((j.y+j.height-1-y)*usedWidth+j.x+x)*4+3]);
                layers.write(alpha.data(), alpha.size());
            }
        }
        writeLayersSeconds += std::chrono::duration<double>(CaptureClock::now() - writeStart).count();
        jobs.clear();
        atlasX = atlasY = shelf = usedWidth = 0;
    };
    std::map<GLuint, std::pair<GLint, GLint>> filters;
    for (const auto& command : layersToDraw)
    {
        if (failed) break;
        const auto& tag = gVertexTags[command.first];
        seenActor = seenActor || relevant(tag);
        if (!seenActor) continue;

        float minX = 800, minY = 600, maxX = 0, maxY = 0;
        bool hasNormal = false, hasAdditive = false;
        for (int i = command.first; i < command.first + command.count; ++i)
        {
            const auto& vertex = gVertices[i];
            minX = std::min(minX, vertex.sx); minY = std::min(minY, vertex.sy);
            maxX = std::max(maxX, vertex.sx); maxY = std::max(maxY, vertex.sy);
            const bool additive = (command.state.blendDst == GL_ONE && !command.state.mixedBlend)
                || (command.state.mixedBlend && vertex.sz != 0);
            hasAdditive |= additive;
            hasNormal |= !additive;
        }
        const int left = std::clamp(int(std::floor(minX)) - 1, 0, 800);
        const int top = std::clamp(int(std::floor(minY)) - 1, 0, 600);
        const int width = std::clamp(int(std::ceil(maxX)) + 1, 0, 800) - left;
        const int height = std::clamp(int(std::ceil(maxY)) + 1, 0, 600) - top;
        if (width <= 0 || height <= 0) continue;
        const int bottom = 600 - top - height;
        if (command.state.useTexture && !filters.contains(command.state.texture))
        {
            glBindTexture(GL_TEXTURE_2D, command.state.texture);
            auto& [minFilter, magFilter] = filters[command.state.texture];
            glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, &minFilter);
            glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, &magFilter);
            gAppliedTextureValid = false;
        }
        GfxApplyState(command.state);
        glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);

        for (int mode : {1, 2})
        {
            if (mode == 1 ? !hasNormal : !hasAdditive) continue;
            if (atlasX + width > atlasSize)
            {
                atlasX = 0;
                atlasY += shelf;
                shelf = 0;
            }
            if (atlasY + height > atlasSize) readAtlas();
            glViewport(atlasX-left, atlasY-bottom, 800, 600);
            glScissor(atlasX, atlasY, width, height);
            glUniform1i(gLayerMode, command.state.mixedBlend ? mode : 3);
            glClear(GL_COLOR_BUFFER_BIT);
            glDrawArrays(command.mode, command.first, command.count);
            jobs.push_back({tag, mode, left, top, width, height, atlasX, atlasY});
            shelf = std::max(shelf, height);
            atlasX += width;
            usedWidth = std::max(usedWidth, atlasX);
        }
        gAppliedStateValid = false;
    }
    readAtlas();
    glUniform1i(gLayerMode, 0);
    glClearColor(clear[0], clear[1], clear[2], clear[3]);
    glDisable(GL_SCISSOR_TEST);
    glBindFramebuffer(GL_FRAMEBUFFER, destination);
    glViewport(viewport[0], viewport[1], viewport[2], viewport[3]);
    glDeleteFramebuffers(1, &framebuffer);
    glDeleteTextures(1, &target);
    gAppliedStateValid = gAppliedTextureValid = false;
    GfxApplyState(savedAppliedState);
    for (const auto& [id, filter] : filters)
    {
        glBindTexture(GL_TEXTURE_2D, id);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter.first);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter.second);
    }
    glBindTexture(GL_TEXTURE_2D, texture);
    glBlendFuncSeparate(oldBlend[0], oldBlend[1], oldBlend[2], oldBlend[3]);
    gAppliedState = savedAppliedState;
    gAppliedStateValid = savedStateValid;
    gAppliedTextureValid = savedTextureValid;
    if (verifyPixels)
    {
        glReadPixels(viewport[0], viewport[1], 800, 600, GL_RGBA, GL_UNSIGNED_BYTE, rgbAfter.data());
        failed = failed || (rgbBefore != rgbAfter);
    }
    failed = failed || !layers || glGetError() != GL_NO_ERROR;
    replaySeconds += std::chrono::duration<double>(CaptureClock::now() - replayStart).count()
        - (readbackSeconds + writeLayersSeconds - ioBefore);
}

void CaptureLayers()
{
    using namespace PvzRl::V171;
    if (active && compareAtlas)
    {
        const bool previousSeen = seenActor;
        layers.swap(referenceLayers);
        CaptureLayers(false);
        layers.swap(referenceLayers);
        seenActor = previousSeen;
    }
    CaptureLayers(compactAtlas);
}
}
