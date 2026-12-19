package com.geboou.mcjepa;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientLifecycleEvents;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.rendering.v1.WorldRenderEvents;
import net.minecraft.client.MinecraftClient;
import net.minecraft.client.network.ClientPlayerEntity;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Client-side Fabric Mod exposing tick-locked 4D continuous actions and
 * render-thread 224x224 framebuffer capture for zju3dv/SADL JEPA World Models.
 */
public class McJepaBridgeMod implements ClientModInitializer {

    public static final String MOD_ID = "mc_jepa_bridge";
    public static final Logger LOGGER = LoggerFactory.getLogger(MOD_ID);
    public static final int DEFAULT_PORT = 8765;

    private static final AtomicBoolean remoteActive = new AtomicBoolean(false);
    private static final AtomicLong tickCounter = new AtomicLong(0);
    private static volatile float targetForward = 0.0f;
    private static volatile float targetStrafe = 0.0f;

    private static final AtomicReference<PendingStep> pendingStep = new AtomicReference<>(null);
    private static final ConcurrentLinkedQueue<PendingCapture> pendingCaptures = new ConcurrentLinkedQueue<>();
    private static JepaWebSocketServer server;

    private record PendingStep(
            float forward,
            float strafe,
            float dyaw,
            float dpitch,
            int imgSize,
            CompletableFuture<JsonObject> future
    ) {}

    private record PendingCapture(
            long tickId,
            float[] appliedAction,
            int imgSize,
            CompletableFuture<JsonObject> future
    ) {}

    public static boolean isRemoteControlActive() {
        return remoteActive.get();
    }

    public static float getTargetForward() {
        return targetForward;
    }

    public static float getTargetStrafe() {
        return targetStrafe;
    }

    public static long getTickCounter() {
        return tickCounter.get();
    }

    public static void releaseControl() {
        remoteActive.set(false);
        targetForward = 0.0f;
        targetStrafe = 0.0f;
    }

    public static CompletableFuture<JsonObject> enqueueStep(
            float forward, float strafe, float dyaw, float dpitch, int imgSize
    ) {
        CompletableFuture<JsonObject> fut = new CompletableFuture<>();
        PendingStep prev = pendingStep.getAndSet(new PendingStep(forward, strafe, dyaw, dpitch, imgSize, fut));
        if (prev != null && !prev.future.isDone()) {
            JsonObject err = new JsonObject();
            err.addProperty("ok", false);
            err.addProperty("error", "Superseded by newer step");
            prev.future.complete(err);
        }
        return fut;
    }

    public static CompletableFuture<JsonObject> enqueueCaptureOnly(int imgSize) {
        CompletableFuture<JsonObject> fut = new CompletableFuture<>();
        pendingCaptures.add(new PendingCapture(tickCounter.get(), new float[]{0f, 0f, 0f, 0f}, imgSize, fut));
        return fut;
    }

    public static CompletableFuture<JsonObject> enqueueChatCommand(String rawCmd) {
        CompletableFuture<JsonObject> fut = new CompletableFuture<>();
        MinecraftClient client = MinecraftClient.getInstance();
        client.execute(() -> {
            JsonObject resp = new JsonObject();
            if (client.player != null && client.player.networkHandler != null) {
                String clean = rawCmd.startsWith("/") ? rawCmd.substring(1) : rawCmd;
                client.player.networkHandler.sendChatCommand(clean);
                resp.addProperty("ok", true);
                resp.addProperty("command", clean);
            } else {
                resp.addProperty("ok", false);
                resp.addProperty("error", "Player not in world");
            }
            fut.complete(resp);
        });
        return fut;
    }

    @Override
    public void onInitializeClient() {
        int port = Integer.parseInt(System.getProperty("mcjepa.port", String.valueOf(DEFAULT_PORT)));
        server = new JepaWebSocketServer(port);
        server.start();

        // Apply continuous action strictly on the client tick thread
        ClientTickEvents.START_CLIENT_TICK.register(client -> {
            long tick = tickCounter.incrementAndGet();
            PendingStep step = pendingStep.getAndSet(null);
            if (step == null) {
                return;
            }
            ClientPlayerEntity player = client.player;
            if (player == null) {
                JsonObject err = new JsonObject();
                err.addProperty("ok", false);
                err.addProperty("error", "Player not in world");
                step.future.complete(err);
                return;
            }
            if (client.currentScreen != null) {
                client.setScreen(null);
            }
            remoteActive.set(true);
            targetForward = Math.max(-1.0f, Math.min(1.0f, step.forward));
            targetStrafe = Math.max(-1.0f, Math.min(1.0f, step.strafe));

            float newYaw = player.getYaw() + step.dyaw;
            float newPitch = Math.max(-85.0f, Math.min(85.0f, player.getPitch() + step.dpitch));
            player.setYaw(newYaw);
            player.setPitch(newPitch);
            player.headYaw = newYaw;

            // Schedule framebuffer capture on the next render pass (same tick_id!)
            pendingCaptures.add(new PendingCapture(
                    tick,
                    new float[]{targetForward, targetStrafe, step.dyaw, step.dpitch},
                    step.imgSize,
                    step.future
            ));
        });

        // Release continuous input at the end of every tick so each step RPC drives EXACTLY 1 tick
        ClientTickEvents.END_CLIENT_TICK.register(client -> releaseControl());

        // Read framebuffer strictly on the Render Thread and drain all queued captures
        WorldRenderEvents.END.register(context -> {
            if (pendingCaptures.isEmpty()) {
                return;
            }
            MinecraftClient client = MinecraftClient.getInstance();
            ClientPlayerEntity player = client.player;
            PendingCapture cap;
            while ((cap = pendingCaptures.poll()) != null) {
                if (player == null) {
                    JsonObject err = new JsonObject();
                    err.addProperty("ok", false);
                    err.addProperty("error", "Player not in world during render");
                    cap.future.complete(err);
                    continue;
                }
                try {
                    String b64 = FrameCapture.captureSquareRgbBase64(client, cap.imgSize);
                    JsonObject resp = new JsonObject();
                    resp.addProperty("ok", true);
                    resp.addProperty("tick_id", cap.tickId);
                    resp.addProperty("size", cap.imgSize);
                    resp.addProperty("frame_rgb_b64", b64);

                    JsonArray stateArr = new JsonArray();
                    stateArr.add(player.getX());
                    stateArr.add(player.getY());
                    stateArr.add(player.getZ());
                    stateArr.add(player.getYaw());
                    stateArr.add(player.getPitch());
                    resp.add("state", stateArr);

                    JsonArray actArr = new JsonArray();
                    for (float v : cap.appliedAction) actArr.add(v);
                    resp.add("action_applied", actArr);

                    cap.future.complete(resp);
                } catch (Exception ex) {
                    JsonObject err = new JsonObject();
                    err.addProperty("ok", false);
                    err.addProperty("error", ex.toString());
                    cap.future.complete(err);
                }
            }
        });

        ClientLifecycleEvents.CLIENT_STOPPING.register(client -> {
            releaseControl();
            if (server != null) {
                try {
                    server.stop(500);
                } catch (InterruptedException ignored) {
                    Thread.currentThread().interrupt();
                }
            }
        });
    }
}
