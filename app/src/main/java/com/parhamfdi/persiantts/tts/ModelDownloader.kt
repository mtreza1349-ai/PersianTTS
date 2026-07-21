package com.parhamfdi.persiantts.tts

import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL

/**
 * Downloads Persian Chatterbox ONNX pack from a GitHub Release (or any HTTPS base URL).
 * Expected layout under [baseUrl]:
 *   onnx/speech_encoder.onnx(+_data)
 *   onnx/embed_tokens.onnx(+_data)
 *   onnx/language_model.onnx(+_data)
 *   onnx/conditional_decoder.onnx(+_data)
 *   default_voice.wav
 */
class ModelDownloader(
    private val store: ModelStore,
    private val baseUrl: String,
) {
    data class Progress(val file: String, val done: Long, val total: Long)

    fun download(onProgress: (Progress) -> Unit = {}) {
        val files = listOf(
            "default_voice.wav" to store.voiceFile,
            "onnx/speech_encoder.onnx" to File(store.onnxDir, "speech_encoder.onnx"),
            "onnx/speech_encoder.onnx_data" to File(store.onnxDir, "speech_encoder.onnx_data"),
            "onnx/embed_tokens.onnx" to File(store.onnxDir, "embed_tokens.onnx"),
            "onnx/embed_tokens.onnx_data" to File(store.onnxDir, "embed_tokens.onnx_data"),
            "onnx/language_model.onnx" to File(store.onnxDir, "language_model.onnx"),
            "onnx/language_model.onnx_data" to File(store.onnxDir, "language_model.onnx_data"),
            "onnx/conditional_decoder.onnx" to File(store.onnxDir, "conditional_decoder.onnx"),
            "onnx/conditional_decoder.onnx_data" to File(store.onnxDir, "conditional_decoder.onnx_data"),
        )

        for ((remote, local) in files) {
            if (local.isFile && local.length() > 0L) continue
            downloadFile("$baseUrl/$remote", local) { done, total ->
                onProgress(Progress(remote, done, total))
            }
        }
        store.markReady()
    }

    private fun downloadFile(url: String, dest: File, onProgress: (Long, Long) -> Unit) {
        dest.parentFile?.mkdirs()
        val tmp = File(dest.parentFile, dest.name + ".part")
        val conn = (URL(url).openConnection() as HttpURLConnection).apply {
            connectTimeout = 60_000
            readTimeout = 120_000
            instanceFollowRedirects = true
        }
        conn.inputStream.use { input ->
            val total = conn.contentLengthLong.coerceAtLeast(-1L)
            FileOutputStream(tmp).use { output ->
                val buf = ByteArray(1024 * 256)
                var done = 0L
                while (true) {
                    val n = input.read(buf)
                    if (n <= 0) break
                    output.write(buf, 0, n)
                    done += n
                    onProgress(done, total)
                }
            }
        }
        if (!tmp.renameTo(dest)) {
            tmp.copyTo(dest, overwrite = true)
            tmp.delete()
        }
    }
}
