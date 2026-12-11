"""Opt-in hidden frame capture and V9 specialty starting sun."""


def install(source, patch):
    patch("PvzRlV8Preset.inc", [
        ("(sun != 2000 && sun != 5000)", "(sun != 2000 && sun != 3000 && sun != 5000)"),
    ], None)
    patch("PvzRlBridge.inc", [
        ('    else if (operation == "v8_preset")', '''    else if (operation == "v9_capture")
    {
        if (PvzRl::mode != "hidden-draw" || !app.mBoard || !app.mGLInterface)
            return "V9 capture requires an isolated hidden drawing session";
        app.mWidgetManager->MarkAllDirty();
        app.mWidgetManager->DrawScreen();
        if (!app.mGLInterface->CaptureV9())
            return "V9 framebuffer readback failed";
    }
    else if (operation == "v8_preset")'''),
    ], "SexyAppFramework/graphics/GLInterface.h")
    patch("SexyAppFramework/graphics/GLInterface.h", [
        ("Flush();", "Flush();\n\tbool CaptureV9();"),
    ], None)
    patch("SexyAppFramework/graphics/GLInterface.cpp", [
        ("void GLInterface::Flush()", '''bool GLInterface::CaptureV9()
{
    GfxFlush();
    GLint viewport[4];
    glGetIntegerv(GL_VIEWPORT, viewport);
    const int width = viewport[2], height = viewport[3];
    if (width <= 0 || height <= 0) return false;
    std::vector<unsigned char> pixels(static_cast<size_t>(width) * height * 4);
    glReadPixels(viewport[0], viewport[1], width, height, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
    if (glGetError() != GL_NO_ERROR) return false;
    const auto filename = std::filesystem::u8path(Sexy::GetAppDataFolder()) / "v9-frame.ppm";
    std::ofstream out(filename, std::ios::binary);
    out << "P6\\n" << width << ' ' << height << "\\n255\\n";
    std::vector<unsigned char> row(static_cast<size_t>(width) * 3);
    for (int y = height - 1; y >= 0; --y)
    {
        const auto* src = pixels.data() + static_cast<size_t>(y) * width * 4;
        for (int x = 0; x < width; ++x)
            std::copy_n(src + 4*x, 3, row.data() + 3*x);
        out.write(reinterpret_cast<const char*>(row.data()), row.size());
    }
    return static_cast<bool>(out);
}

void GLInterface::Flush()'''),
        ("#include <cstring>", "#include <cstring>\n#include <fstream>\n#include <filesystem>"),
    ], "Common.h")
