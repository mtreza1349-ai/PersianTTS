package com.parhamfdi.persiantts.tts

import android.content.Context
import java.io.File

/**
 * On-device model layout. Large Chatterbox ONNX packs are downloaded once into app files,
 * then used offline.
 */
class ModelStore(context: Context) {
    val root: File = File(context.filesDir, "chatterbox_fa").apply { mkdirs() }
    val onnxDir: File = File(root, "onnx").apply { mkdirs() }
    val voiceFile: File = File(root, "default_voice.wav")
    val readyMarker: File = File(root, ".ready")

    fun isReady(): Boolean = readyMarker.isFile &&
        File(onnxDir, "speech_encoder.onnx").isFile &&
        File(onnxDir, "embed_tokens.onnx").isFile &&
        File(onnxDir, "language_model.onnx").isFile &&
        File(onnxDir, "conditional_decoder.onnx").isFile &&
        voiceFile.isFile

    fun markReady() {
        readyMarker.writeText("ok\n")
    }
}
