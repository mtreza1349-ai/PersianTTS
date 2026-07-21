package com.parhamfdi.persiantts.tts

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.max
import kotlin.math.min

/**
 * Minimal on-device Chatterbox ONNX runner (Persian finetune pack).
 * Expects the same 4 ONNX modules as onnx-community chatterbox exports.
 */
class ChatterboxEngine(private val store: ModelStore) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val opts = OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(max(1, Runtime.getRuntime().availableProcessors() / 2))
    }

    private val speechEncoder = env.createSession(File(store.onnxDir, "speech_encoder.onnx").absolutePath, opts)
    private val embedTokens = env.createSession(File(store.onnxDir, "embed_tokens.onnx").absolutePath, opts)
    private val languageModel = env.createSession(File(store.onnxDir, "language_model.onnx").absolutePath, opts)
    private val decoder = env.createSession(File(store.onnxDir, "conditional_decoder.onnx").absolutePath, opts)

    fun synthesize(text: String, maxNewTokens: Int = 256, exaggeration: Float = 0.5f): FloatArray {
        require(text.isNotBlank()) { "Text is empty" }
        val voice = loadWavMono(store.voiceFile, S3GEN_SR)

        // Persian finetune is used without a language tag (same as PC path).
        var inputIds = naiveTokenize(text)
        var positionIds = LongArray(inputIds.size) { idx -> (idx - 1L).coerceAtLeast(-1L) }

        var generateTokens = longArrayOf(START_SPEECH_TOKEN)
        var past: MutableMap<String, OnnxTensor>? = null
        var attentionMask: LongArray? = null
        var promptToken: LongArray? = null
        var refX: FloatArray? = null
        var promptFeat: Array<FloatArray>? = null

        try {
            for (step in 0 until maxNewTokens) {
                val embeds = runEmbed(inputIds, positionIds, exaggeration)
                val embedsUse: Array<FloatArray>
                if (step == 0) {
                    val se = runSpeechEncoder(voice)
                    promptToken = se.promptToken
                    refX = se.refX
                    promptFeat = se.promptFeat
                    embedsUse = concatEmbeds(se.condEmb, embeds)
                    val seq = embedsUse.size
                    attentionMask = LongArray(seq) { 1L }
                    past = emptyPast(1)
                } else {
                    embedsUse = embeds
                }

                val lm = runLanguageModel(embedsUse, attentionMask!!, past!!)
                past.values.forEach { it.close() }
                past = lm.present
                val logits = lm.logitsLast
                val next = argmax(applyRepetitionPenalty(generateTokens, logits, 1.2f))
                generateTokens += next
                if (next == STOP_SPEECH_TOKEN) break

                inputIds = longArrayOf(next)
                positionIds = longArrayOf((step + 1).toLong())
                attentionMask = attentionMask!! + 1L
            }
        } finally {
            past?.values?.forEach { it.close() }
        }

        val speechTokens = generateTokens.drop(1).dropLastWhile { it == STOP_SPEECH_TOKEN }.toLongArray()
        val allTokens = (promptToken ?: longArrayOf()) + speechTokens
        return runDecoder(allTokens, refX!!, promptFeat!!)
    }

    fun play(wav: FloatArray) {
        val sampleRate = S3GEN_SR
        val minBuf = AudioTrack.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_OUT_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        )
        val track = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setSampleRate(sampleRate)
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build()
            )
            .setBufferSizeInBytes(max(minBuf, wav.size * 2))
            .setTransferMode(AudioTrack.MODE_STATIC)
            .build()

        val pcm = ShortArray(wav.size) { i ->
            val v = (wav[i] * 32767f).coerceIn(-32768f, 32767f)
            v.toInt().toShort()
        }
        track.write(pcm, 0, pcm.size)
        track.play()
        // Keep playing until done (approx)
        val ms = (wav.size * 1000L) / sampleRate + 200
        Thread.sleep(ms)
        track.stop()
        track.release()
    }

    private fun runEmbed(inputIds: LongArray, positionIds: LongArray, exaggeration: Float): Array<FloatArray> {
        val feeds = mapOf(
            "input_ids" to OnnxTensor.createTensor(env, arrayOf(inputIds)),
            "position_ids" to OnnxTensor.createTensor(env, arrayOf(positionIds)),
            "exaggeration" to OnnxTensor.createTensor(env, floatArrayOf(exaggeration)),
        )
        return feeds.use { f ->
            embedTokens.run(f).use { out ->
                @Suppress("UNCHECKED_CAST")
                (out[0].value as Array<Array<FloatArray>>)[0]
            }
        }
    }

    private data class SpeechEnc(
        val condEmb: Array<FloatArray>,
        val promptToken: LongArray,
        val refX: FloatArray,
        val promptFeat: Array<FloatArray>,
    )

    private fun runSpeechEncoder(audio: FloatArray): SpeechEnc {
        val input = OnnxTensor.createTensor(env, arrayOf(audio))
        input.use {
            speechEncoder.run(mapOf("audio_values" to it)).use { out ->
                @Suppress("UNCHECKED_CAST")
                val cond = (out[0].value as Array<Array<FloatArray>>)[0]
                @Suppress("UNCHECKED_CAST")
                val prompt = (out[1].value as Array<LongArray>)[0]
                @Suppress("UNCHECKED_CAST")
                val ref = (out[2].value as Array<FloatArray>)[0]
                @Suppress("UNCHECKED_CAST")
                val feat = (out[3].value as Array<Array<FloatArray>>)[0]
                return SpeechEnc(cond, prompt, ref, feat)
            }
        }
    }

    private data class LmOut(val logitsLast: FloatArray, val present: MutableMap<String, OnnxTensor>)

    private fun runLanguageModel(
        embeds: Array<FloatArray>,
        attentionMask: LongArray,
        past: Map<String, OnnxTensor>,
    ): LmOut {
        val feeds = HashMap<String, OnnxTensor>()
        feeds["inputs_embeds"] = OnnxTensor.createTensor(env, arrayOf(embeds))
        feeds["attention_mask"] = OnnxTensor.createTensor(env, arrayOf(attentionMask))
        feeds.putAll(past)
        return try {
            languageModel.run(feeds).use { out ->
                @Suppress("UNCHECKED_CAST")
                val logits = (out[0].value as Array<Array<FloatArray>>)[0]
                val last = logits.last()
                val present = mutableMapOf<String, OnnxTensor>()
                // Outputs: logits + present_key_values for each layer
                var idx = 1
                for (layer in 0 until NUM_LAYERS) {
                    for (kv in listOf("key", "value")) {
                        val name = "past_key_values.$layer.$kv"
                        // Keep a copy by creating a new tensor from values
                        @Suppress("UNCHECKED_CAST")
                        val arr = out[idx].value as Array<*>
                        present[name] = OnnxTensor.createTensor(env, arr)
                        idx++
                    }
                }
                LmOut(last, present)
            }
        } finally {
            feeds["inputs_embeds"]?.close()
            feeds["attention_mask"]?.close()
        }
    }

    private fun runDecoder(
        speechTokens: LongArray,
        speakerEmbeddings: FloatArray,
        speakerFeatures: Array<FloatArray>,
    ): FloatArray {
        val feeds = mapOf(
            "speech_tokens" to OnnxTensor.createTensor(env, arrayOf(speechTokens)),
            "speaker_embeddings" to OnnxTensor.createTensor(env, arrayOf(speakerEmbeddings)),
            "speaker_features" to OnnxTensor.createTensor(env, arrayOf(speakerFeatures)),
        )
        return feeds.use { f ->
            decoder.run(f).use { out ->
                @Suppress("UNCHECKED_CAST")
                (out[0].value as Array<FloatArray>)[0]
            }
        }
    }

    private fun emptyPast(batch: Int): MutableMap<String, OnnxTensor> {
        val map = mutableMapOf<String, OnnxTensor>()
        for (layer in 0 until NUM_LAYERS) {
            for (kv in listOf("key", "value")) {
                val shape = longArrayOf(batch.toLong(), NUM_KV_HEADS.toLong(), 0L, HEAD_DIM.toLong())
                val buf = FloatBuffer.allocate(0)
                map["past_key_values.$layer.$kv"] = OnnxTensor.createTensor(env, buf, shape)
            }
        }
        return map
    }

    override fun close() {
        speechEncoder.close()
        embedTokens.close()
        languageModel.close()
        decoder.close()
        opts.close()
    }

    companion object {
        const val S3GEN_SR = 24_000
        const val START_SPEECH_TOKEN = 6561L
        const val STOP_SPEECH_TOKEN = 6562L
        const val NUM_LAYERS = 30
        const val NUM_KV_HEADS = 16
        const val HEAD_DIM = 64

        /**
         * Temporary tokenizer: maps characters to a stable hash space.
         * Replaced once the official Chatterbox tokenizer assets are bundled in the model pack.
         */
        fun naiveTokenize(text: String): LongArray {
            // Keep within text vocab range used by chatterbox multilingual (~2454).
            // Replaced by official tokenizer assets when the model pack is present.
            val ids = text.map { ch -> (ch.code % 2400) + 10L }.toLongArray()
            return if (ids.isEmpty()) longArrayOf(10L) else ids
        }

        fun concatEmbeds(a: Array<FloatArray>, b: Array<FloatArray>): Array<FloatArray> = a + b

        fun argmax(logits: FloatArray): Long {
            var best = 0
            var bestV = Float.NEGATIVE_INFINITY
            for (i in logits.indices) {
                if (logits[i] > bestV) {
                    bestV = logits[i]
                    best = i
                }
            }
            return best.toLong()
        }

        fun applyRepetitionPenalty(prev: LongArray, logits: FloatArray, penalty: Float): FloatArray {
            val out = logits.copyOf()
            for (id in prev) {
                val i = id.toInt()
                if (i in out.indices) {
                    out[i] = if (out[i] < 0) out[i] * penalty else out[i] / penalty
                }
            }
            return out
        }

        fun loadWavMono(file: File, targetSr: Int): FloatArray {
            // Minimal PCM16 WAV reader (mono). Resample with linear if needed.
            val bytes = file.readBytes()
            require(bytes.size > 44) { "Invalid wav" }
            val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            require(bb.getInt(0) == 0x46464952) { "Not RIFF" } // RIFF
            val channels = bb.getShort(22).toInt()
            val sr = bb.getInt(24)
            val bits = bb.getShort(34).toInt()
            require(bits == 16) { "Only PCM16 supported for default voice" }
            var dataOffset = 12
            while (dataOffset + 8 < bytes.size) {
                val id = bb.getInt(dataOffset)
                val size = bb.getInt(dataOffset + 4)
                if (id == 0x61746164) { // data
                    val start = dataOffset + 8
                    val samples = size / 2 / max(1, channels)
                    val mono = FloatArray(samples)
                    var o = 0
                    var i = start
                    while (o < samples) {
                        var acc = 0
                        for (c in 0 until channels) {
                            acc += bb.getShort(i).toInt()
                            i += 2
                        }
                        mono[o] = (acc / channels) / 32768f
                        o++
                    }
                    return if (sr == targetSr) mono else resampleLinear(mono, sr, targetSr)
                }
                dataOffset += 8 + size
            }
            error("No data chunk")
        }

        private fun resampleLinear(input: FloatArray, src: Int, dst: Int): FloatArray {
            if (src == dst) return input
            val outLen = max(1, (input.size.toLong() * dst / src).toInt())
            val out = FloatArray(outLen)
            val ratio = src.toDouble() / dst
            for (i in out.indices) {
                val x = i * ratio
                val i0 = x.toInt().coerceIn(0, input.lastIndex)
                val i1 = min(input.lastIndex, i0 + 1)
                val t = (x - i0).toFloat()
                out[i] = input[i0] * (1 - t) + input[i1] * t
            }
            return out
        }
    }
}

private inline fun <T> Map<String, OnnxTensor>.use(block: (Map<String, OnnxTensor>) -> T): T {
    try {
        return block(this)
    } finally {
        values.forEach { it.close() }
    }
}

private inline fun <T> OrtSession.Result.use(block: (OrtSession.Result) -> T): T {
    try {
        return block(this)
    } finally {
        close()
    }
}

private operator fun LongArray.plus(value: Long): LongArray = this + longArrayOf(value)
