package com.geboou.mcjepa.mixin;

import com.geboou.mcjepa.McJepaBridgeMod;
import net.minecraft.client.input.Input;
import net.minecraft.client.input.KeyboardInput;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Cleanly injects continuous [-1, 1] forward/strafe movement directly into
 * Minecraft's KeyboardInput without OS mouse/keyboard hijacking.
 */
@Mixin(KeyboardInput.class)
public abstract class KeyboardInputMixin extends Input {

    @Inject(method = "tick", at = @At("TAIL"))
    private void mcjepa$injectContinuousInput(boolean slowDown, float slowDownFactor, CallbackInfo ci) {
        if (!McJepaBridgeMod.isRemoteControlActive()) {
            return;
        }
        float fwd = McJepaBridgeMod.getTargetForward();
        float str = McJepaBridgeMod.getTargetStrafe();
        if (slowDown) {
            fwd *= slowDownFactor;
            str *= slowDownFactor;
        }
        this.movementForward = Math.max(-1.0f, Math.min(1.0f, fwd));
        this.movementSideways = Math.max(-1.0f, Math.min(1.0f, str));
        this.pressingForward = fwd > 0.1f;
        this.pressingBack = fwd < -0.1f;
        this.pressingLeft = str > 0.1f;
        this.pressingRight = str < -0.1f;
        this.jumping = false;
        this.sneaking = false;
    }
}
