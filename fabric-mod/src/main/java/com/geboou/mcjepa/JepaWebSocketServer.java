package com.geboou.mcjepa;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.java_websocket.WebSocket;
import org.java_websocket.handshake.ClientHandshake;
import org.java_websocket.server.WebSocketServer;

import java.net.InetSocketAddress;
import java.util.concurrent.CompletableFuture;

/**
 * Localhost-only WebSocket server (ws://127.0.0.1:8765) bridging Python <-> Minecraft Java.
 * Protocol messages (JSON):
 *   {"cmd": "ping"}
 *   {"cmd": "capture", "size": 224}
 *   {"cmd": "step", "action": [forward, strafe, dyaw, dpitch], "size": 224}
 *   {"cmd": "stop_control"}
 *   {"cmd": "chat_command", "command": "tp @p 0 64 0 0 0"}
 */
public class JepaWebSocketServer extends WebSocketServer {

    public JepaWebSocketServer(int port) {
        super(new InetSocketAddress("127.0.0.1", port));
        setReuseAddr(true);
    }

    @Override
    public void onOpen(WebSocket conn, ClientHandshake handshake) {
        McJepaBridgeMod.LOGGER.info("[mc-jepa-bridge] Python client connected from {}", conn.getRemoteSocketAddress());
    }

    @Override
    public void onClose(WebSocket conn, int code, String reason, boolean remote) {
        McJepaBridgeMod.releaseControl();
        McJepaBridgeMod.LOGGER.info("[mc-jepa-bridge] Python client disconnected; control released.");
    }

    @Override
    public void onMessage(WebSocket conn, String message) {
        try {
            JsonObject req = JsonParser.parseString(message).getAsJsonObject();
            String cmd = req.has("cmd") ? req.get("cmd").getAsString() : "";
            int imgSize = req.has("size") ? req.get("size").getAsInt() : 224;

            switch (cmd) {
                case "ping" -> {
                    JsonObject resp = new JsonObject();
                    resp.addProperty("ok", true);
                    resp.addProperty("mod", "mc-jepa-bridge");
                    resp.addProperty("version", "1.0.0");
                    resp.addProperty("tick_id", McJepaBridgeMod.getTickCounter());
                    conn.send(resp.toString());
                }
                case "stop_control" -> {
                    McJepaBridgeMod.releaseControl();
                    JsonObject resp = new JsonObject();
                    resp.addProperty("ok", true);
                    conn.send(resp.toString());
                }
                case "chat_command" -> {
                    String rawCmd = req.get("command").getAsString();
                    CompletableFuture<JsonObject> fut = McJepaBridgeMod.enqueueChatCommand(rawCmd);
                    fut.thenAccept(resp -> {
                        if (conn.isOpen()) conn.send(resp.toString());
                    });
                }
                case "capture" -> {
                    CompletableFuture<JsonObject> fut = McJepaBridgeMod.enqueueCaptureOnly(imgSize);
                    fut.thenAccept(resp -> {
                        if (conn.isOpen()) conn.send(resp.toString());
                    });
                }
                case "step" -> {
                    JsonArray actArr = req.getAsJsonArray("action");
                    float forward = actArr.get(0).getAsFloat();
                    float strafe = actArr.get(1).getAsFloat();
                    float dyaw = actArr.get(2).getAsFloat();
                    float dpitch = actArr.get(3).getAsFloat();
                    CompletableFuture<JsonObject> fut = McJepaBridgeMod.enqueueStep(forward, strafe, dyaw, dpitch, imgSize);
                    fut.thenAccept(resp -> {
                        if (conn.isOpen()) conn.send(resp.toString());
                    });
                }
                default -> {
                    JsonObject err = new JsonObject();
                    err.addProperty("ok", false);
                    err.addProperty("error", "Unknown cmd: " + cmd);
                    conn.send(err.toString());
                }
            }
        } catch (Exception ex) {
            JsonObject err = new JsonObject();
            err.addProperty("ok", false);
            err.addProperty("error", ex.getMessage() != null ? ex.getMessage() : ex.toString());
            if (conn.isOpen()) conn.send(err.toString());
        }
    }

    @Override
    public void onError(WebSocket conn, Exception ex) {
        McJepaBridgeMod.LOGGER.error("[mc-jepa-bridge] WebSocket error", ex);
    }

    @Override
    public void onStart() {
        McJepaBridgeMod.LOGGER.info("[mc-jepa-bridge] WebSocket listening on ws://127.0.0.1:{}", getPort());
    }
}
