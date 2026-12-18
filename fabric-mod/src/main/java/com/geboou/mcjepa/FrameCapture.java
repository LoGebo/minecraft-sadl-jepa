package com.geboou.mcjepa;

import net.minecraft.client.MinecraftClient;
import net.minecraft.client.texture.NativeImage;
import net.minecraft.client.util.ScreenshotRecorder;

import java.util.Base64;

/**
 * Render-thread safe framebuffer capture -> center-square crop -> 224x224 RGB uint8.
 * Works natively on macOS Apple Silicon OpenGL 3.2 Core Profile without leaking native memory.
 */
public final class FrameCapture {

    private FrameCapture() {}

    public static String captureSquareRgbBase64(MinecraftClient client, int targetSize) {
        NativeImage img = ScreenshotRecorder.takeScreenshot(client.getFramebuffer());
        try {
            int srcW = img.getWidth();
            int srcH = img.getHeight();
            int crop = Math.min(srcW, srcH);
            int x0 = (srcW - crop) / 2;
            int y0 = (srcH - crop) / 2;

            byte[] rgb = new byte[targetSize * targetSize * 3];
            int idx = 0;
            for (int ty = 0; ty < targetSize; ty++) {
                int sy = y0 + (int) (((ty + 0.5) * crop) / targetSize);
                if (sy >= srcH) sy = srcH - 1;
                for (int tx = 0; tx < targetSize; tx++) {
                    int sx = x0 + (int) (((tx + 0.5) * crop) / targetSize);
                    if (sx >= srcW) sx = srcW - 1;
                    // Minecraft 1.21.1 NativeImage uses ABGR packed int
                    int abgr = img.getColor(sx, sy);
                    rgb[idx++] = (byte) (abgr & 0xFF);
                    rgb[idx++] = (byte) ((abgr >> 8) & 0xFF);
                    rgb[idx++] = (byte) ((abgr >> 16) & 0xFF);
                }
            }
            return Base64.getEncoder().encodeToString(rgb);
        } finally {
            img.close();
        }
    }
}
