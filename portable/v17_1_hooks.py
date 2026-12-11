"""Instrumentation for the isolated pinned Portable render build."""
from pathlib import Path


def install(source, patch):
    for original, target in [('v17_1_render.h', 'PvzRlV171Render.h'), ('v17_1_gl.inc', 'PvzRlV171GL.inc')]:
        (source/'src'/target).write_bytes(Path(__file__).with_name(original).read_bytes())
    patch('Lawn/Board.cpp', [
        ('\t\tRenderItem& aRenderItem = aRenderList[i];\n\t\tswitch (aRenderItem.mRenderObjectType)',
         '''\t\tRenderItem& aRenderItem = aRenderList[i];
        using namespace PvzRl::V171;
        Scope sourceTag({0, static_cast<int>(aRenderItem.mRenderObjectType), i});
\t\tswitch (aRenderItem.mRenderObjectType)'''),
        ('\t\tcase RenderObjectType::RENDER_ITEM_ZOMBIE:\n\t\t{\n\t\t\tZombie* aZombie = aRenderItem.mZombie;',
         '''\t\tcase RenderObjectType::RENDER_ITEM_ZOMBIE:
\t\t{
\t\t\tZombie* aZombie = aRenderItem.mZombie;
            const auto tag = current;
            Scope zombieTag({mZombies.DataArrayGetID(aZombie), tag.source, tag.renderOrder});'''),
    ], '../PvzRlV171Render.h')
    patch('Lawn/Board.cpp', [
        ('\tif (StageHasFog())\n\t{\n\t\tAddUIRenderItem(aRenderList, aRenderItemCount, RenderObjectType::RENDER_ITEM_FOG,',
         '\tif (StageHasFog() || PvzRl::V171::fixtureFog)\n\t{\n\t\tAddUIRenderItem(aRenderList, aRenderItemCount, RenderObjectType::RENDER_ITEM_FOG,'),
        ('\t\t\tint aFadeAmount = mGridCelFog[x][y];',
         '''            const int fixture = PvzRl::V171::fixtureFog;
\t\t\tint aFadeAmount = fixture && !StageHasFog()
                ? std::clamp((x - 3) * fixture / 4, 0, fixture) : mGridCelFog[x][y];'''),
        ('\t\t\tg->SetColor(Color(aColorVariant, aColorVariant, aLightnessVariant, aFadeAmount));',
         '''            if (fixture && !StageHasFog())
                g->SetColor(Color(aColorVariant * 78 / 100, aColorVariant * 54 / 100, aLightnessVariant, aFadeAmount));
            else
\t\t\t    g->SetColor(Color(aColorVariant, aColorVariant, aLightnessVariant, aFadeAmount));'''),
    ], None)
    patch('Lawn/Zombie.cpp', [
        ('\t\taBobsledDamageStatus = aZombieLeader->GetHelmDamageIndex();\n\t}\n\n\tImage* aImage;',
         '''\t\taBobsledDamageStatus = aZombieLeader->GetHelmDamageIndex();
\t}
    auto tag = PvzRl::V171::current;
    if (PvzRl::V171::active) tag.actor = mBoard->mZombies.DataArrayGetID(aZombieLeader);
    tag.track = "bobsled_sled";
    const PvzRl::V171::Scope sledTag(tag);

\tImage* aImage;'''),
        ('\tDrawBungeeCord(g, -22);\n\taBodyReanim->Draw(g);', '''    {
        auto tag = PvzRl::V171::current;
        tag.track = "bungee_rope";
        const PvzRl::V171::Scope cordTag(tag);
\t    DrawBungeeCord(g, -22);
    }
\taBodyReanim->Draw(g);'''),
        ('\t\taDroppedZombie->DrawReanim(&aDropGraphics, aDroppedDrawPos, RENDER_GROUP_NORMAL);',
         '''        auto tag = PvzRl::V171::current;
        if (PvzRl::V171::active) tag.actor = mBoard->mZombies.DataArrayGetID(aDroppedZombie);
        const PvzRl::V171::Scope passengerTag(tag);
\t\taDroppedZombie->DrawReanim(&aDropGraphics, aDroppedDrawPos, RENDER_GROUP_NORMAL);'''),
        ('\t\t\taPlant->Draw(&aPlantGraphics);', '''            auto tag = PvzRl::V171::current;
            tag.actor = 0;
            tag.source = static_cast<int>(RenderObjectType::RENDER_ITEM_PLANT);
            const PvzRl::V171::Scope plantTag(tag);
\t\t\taPlant->Draw(&aPlantGraphics);'''),
        ('void Zombie::DrawIceTrap(Graphics* g, const ZombieDrawPosition& theDrawPos, bool theFront)\n{',
         '''void Zombie::DrawIceTrap(Graphics* g, const ZombieDrawPosition& theDrawPos, bool theFront)
{
    auto tag = PvzRl::V171::current;
    tag.track = "ice_trap_effect";
    const PvzRl::V171::Scope iceTag(tag);'''),
    ], '../PvzRlV171Render.h')
    patch('PvzRlPool.inc', [
        ('            << ",\\\"has_head\\\":" << JsonBool(zombie->mHasHead)',
         '''            << ",\\\"related_id\\\":" << static_cast<unsigned>(zombie->mRelatedZombieID)
            << ",\\\"has_head\\\":" << JsonBool(zombie->mHasHead)'''),
    ], None)
    patch('Lawn/Board.cpp', [
        ('\t\tcase RenderObjectType::RENDER_ITEM_ZOMBIE_SHADOW:\n\t\t{\n\t\t\tZombie* aZombie = aRenderItem.mZombie;',
         '''\t\tcase RenderObjectType::RENDER_ITEM_ZOMBIE_SHADOW:
\t\t{
\t\t\tZombie* aZombie = aRenderItem.mZombie;
            const auto tag = current;
            Scope shadowTag({mZombies.DataArrayGetID(aZombie), tag.source, tag.renderOrder});'''),
    ], None)
    patch('SexyAppFramework/Common.cpp', [
        ('static Sexy::MTRand gMTRand;', 'static Sexy::MTRand gMTRand;\n'
         'std::string PvzRl::V171::RandomState() { return gMTRand.Serialize(); }'),
    ], '../PvzRlV171Render.h')
    patch('PvzpLib/Reanimator.cpp', [
        ('\t\t\tbool aTrackDrawn = DrawTrack(g, aTrackIndex, theRenderGroup, &aTriangleGroup, &aFrameTime);',
         '''            using namespace PvzRl::V171;
            const bool tagTrack = active && (current.actor || current.animation >= 0);
            auto tag = current;
            if (tagTrack)
            {
                tag.animation = static_cast<int>(mReanimationType);
                tag.track = mDefinition->mTracks.tracks[aTrackIndex].mName;
            }
            bool aTrackDrawn;
            {
                Scope trackTag(tag);
                aTrackDrawn = DrawTrack(g, aTrackIndex, theRenderGroup, &aTriangleGroup, &aFrameTime);
            }'''),
    ], '../PvzRlV171Render.h')
    patch('PvzpLib/EffectSystem.h', [
        ('\tint                         mTriangleCount;', '\tint                         mTriangleCount;\n'
         '    PvzRl::V171::Tag mLayerTags[MAX_TRIANGLES];'),
    ], '../PvzRlV171Render.h')
    patch('PvzpLib/EffectSystem.cpp', [
        ('\tconst int aTriangleIndex = mTriangleCount++;', '\tconst int aTriangleIndex = mTriangleCount++;\n'
         '    if (PvzRl::V171::active) mLayerTags[aTriangleIndex] = PvzRl::V171::current;'),
        ('\t\t\tif (mHasMixedDrawModes)', '            const PvzRl::V171::TriangleScope layerTags(\n'
         '                PvzRl::V171::active ? mLayerTags : nullptr);\n\t\t\tif (mHasMixedDrawModes)'),
    ], None)
    patch('Lawn/Board.cpp', [
        ('aReanimation->Draw(g);\n\t\t\tbreak;\n\t\t}\n\n\t\tcase RenderObjectType::RENDER_ITEM_COIN_BANK:',
         '''auto tag = current;
            tag.animation = static_cast<int>(aReanimation->mReanimationType);
            Scope animationTag(tag);
            aReanimation->Draw(g);
\t\t\tbreak;
\t\t}

\t\tcase RenderObjectType::RENDER_ITEM_COIN_BANK:'''),
        ('PvzpParticleSystem* aParticle = aRenderItem.mParticleSytem;\n\t\t\taParticle->Draw(g);',
         '''PvzpParticleSystem* aParticle = aRenderItem.mParticleSytem;
            auto tag = current;
            tag.animation = -2 - static_cast<int>(aParticle->mEffectType);
            Scope particleTag(tag);
            aParticle->Draw(g);'''),
    ], None)
    patch('SexyAppFramework/graphics/GLInterface.cpp', [
        ('static std::vector<GLVertex> gVertices;', 'static std::vector<GLVertex> gVertices;\n'
         'static std::vector<PvzRl::V171::Tag> gVertexTags(MAX_VERTICES);'),
        ('static void GfxSubmit()\n{', '#include <map>\n#include "../../PvzRlV171GL.inc"\n\nstatic void GfxSubmit()\n{'),
        ('\tgDrawCommands.clear();\n\tgNumVertices = 0;',
         '\tCaptureLayers();\n\tgDrawCommands.clear();\n\tgNumVertices = 0;'),
        ('\tgNumVertices += arrCount;', '''    if (PvzRl::V171::active)
    {
        if (gVertexTags.size() < size_t(gNumVertices + arrCount)) gVertexTags.resize(gNumVertices + arrCount);
        std::fill_n(gVertexTags.begin() + gNumVertices, arrCount, PvzRl::V171::current);
    }
\tgNumVertices += arrCount;'''),
        ('\t\tdst += 3;\n\t\tgNumVertices += 3;', '''        if (PvzRl::V171::active)
        {
            if (gVertexTags.size() < size_t(gNumVertices + 3)) gVertexTags.resize(gNumVertices + 3);
            const auto* tags = PvzRl::V171::triangleTags;
            std::fill_n(gVertexTags.begin() + gNumVertices, 3, tags ? tags[tri] : PvzRl::V171::current);
        }
\t\tdst += 3;
\t\tgNumVertices += 3;'''),
        ('\t\tTriVertex* tv = (TriVertex*)theVertices[tri];', '''        const auto* tags = PvzRl::V171::triangleTags;
        const PvzRl::V171::Scope triangleTag(tags ? tags[tri] : PvzRl::V171::current);
\t\tTriVertex* tv = (TriVertex*)theVertices[tri];'''),
        ('\tuniform int u_mixedBlend;', '\tuniform int u_mixedBlend;\n    uniform int u_layerMode;'),
        ('\t\tif (u_mixedBlend != 0) {', '''        if (u_layerMode != 0) {
            if ((u_layerMode == 1 && v_additive != 0.0) || (u_layerMode == 2 && v_additive == 0.0)) discard;
            FRAG_OUT = vec4(fragColor.a);
            return;
        }
\t\tif (u_mixedBlend != 0) {'''),
        ('\tgUfMixedBlend  = glGetUniformLocation(gProgram, "u_mixedBlend");',
         '\tgUfMixedBlend  = glGetUniformLocation(gProgram, "u_mixedBlend");\n'
         '    gLayerMode = glGetUniformLocation(gProgram, "u_layerMode");'),
    ], '../../PvzRlV171Render.h')
    patch('PvzRlV17Capture.inc', [
        ('    if (operation == "v17_capture")', '''    if (operation == "v17_layer_stats")
    {
        using namespace PvzRl::V171;
        std::ofstream stats(std::filesystem::u8path(Sexy::GetAppDataFolder()) / "v17.1-layer-stats.txt");
        stats << drawSeconds << ' ' << replaySeconds << ' ' << readbackSeconds << ' '
              << writeLayersSeconds << ' ' << rgbSeconds << ' ' << atlasBytes;
        return stats ? nullptr : "Cannot save V17.1 layer timing";
    }
    if (operation == "v17_layers")
    {
        using namespace PvzRl::V171;
        const auto profile = std::filesystem::u8path(Sexy::GetAppDataFolder());
        layers.open(profile / "v17.1-layers.bin", std::ios::binary | std::ios::trunc);
        if (!layers) return "Cannot open V17.1 layer capture";
        layers.write("PVZL1", 5);
        current = {};
        failed = seenActor = false;
        int verify = 0;
        input >> verify;
        std::string atlas;
        input >> atlas;
        compactAtlas = atlas == "compact" || atlas == "compare";
        compareAtlas = atlas == "compare";
        if (compareAtlas)
        {
            referenceLayers.open(profile / "v17.1-reference.bin", std::ios::binary | std::ios::trunc);
            if (!referenceLayers)
            {
                layers.close();
                return "Cannot open V17.1 reference atlas";
            }
            referenceLayers.write("PVZL1", 5);
        }
        verifyPixels = verify != 0;
        const auto rng = RandomState();
        active = true;
        const auto drawStart = CaptureClock::now();
        app.mWidgetManager->MarkAllDirty();
        app.mWidgetManager->DrawScreen();
        const auto rgbStart = CaptureClock::now();
        const bool captured = app.mGLInterface->CaptureV9();
        drawSeconds += std::chrono::duration<double>(rgbStart - drawStart).count();
        rgbSeconds += std::chrono::duration<double>(CaptureClock::now() - rgbStart).count();
        active = false;
        layers.close();
        if (compareAtlas) referenceLayers.close();
        if (rng != RandomState()) return "V17.1 draw changed the game RNG";
        return captured && !failed && layers ? nullptr : "V17.1 layer readback failed";
    }
    if (operation == "v17_capture")'''),
        ('    if (operation == "v17_clear")', '''    if (operation == "v17_visual_fixture")
    {
        std::string effect;
        int x, y;
        if (!(input >> effect >> x >> y)) return "Invalid V17.1 visual fixture";
        if (effect == "fog" && x >= 0 && x <= 220)
            PvzRl::V171::fixtureFog = x;
        else if (effect == "ice_core" && x >= 80 && x < 760 && y >= 90 && y < 560)
        {
            ReanimatorEnsureDefinitionLoaded(REANIM_BOSS_ICEBALL, true);
            app.AddReanimation(x, y, 400000, REANIM_BOSS_ICEBALL);
            app.AddPvzpParticle(x, y, 400001, PARTICLE_ICEBALL_TRAIL);
        }
        else return "Invalid V17.1 visual fixture effect or position";
        return nullptr;
    }
    if (operation == "v17_special")
    {
        unsigned id;
        if (!(input >> id)) return "V17.1 special fixture needs a plant ID";
        auto* plant = board.mPlants.DataArrayTryToGet(id);
        if (!plant || plant->mDead || (plant->mSeedType != SEED_ICESHROOM && plant->mSeedType != SEED_CHERRYBOMB && plant->mSeedType != SEED_DOOMSHROOM))
            return "V17.1 special fixture needs a supported live plant";
        plant->DoSpecial();
        return nullptr;
    }
    if (operation == "v17_damage")
    {
        unsigned id;
        int amount;
        if (!(input >> id >> amount) || amount < 1 || amount > 2000)
            return "V17.1 damage fixture needs an ID and valid damage amount";
        auto* actor = board.mZombies.DataArrayTryToGet(id);
        if (!actor || actor->mDead) return "V17.1 damage fixture actor is absent";
        actor->TakeDamage(amount, 0);
        return nullptr;
    }
    if (operation == "v17_clear")'''),
    ], 'PvzRlV171Render.h')
