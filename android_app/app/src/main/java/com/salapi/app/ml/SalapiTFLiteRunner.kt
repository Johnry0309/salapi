package com.salapi.app.ml

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import com.salapi.app.tracking.BoundingBox
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.exp

data class InferenceResult(
    val bbox: BoundingBox,
    val label: String,
    val confidence: Float,
    val isGenuine: Boolean,
    val authenticityScore: Float,
    val latencyMs: Long
)

class SalapiTFLiteRunner(
    context: Context,
    modelAssetName: String = "salapi_multitask_int8.tflite",
    numThreads: Int = 4
) {
    companion object {
        const val INPUT_SIZE = 224
        val CURRENCY_CLASSES = listOf(
            "20_paper",
            "50_paper",
            "100_paper",
            "200_paper",
            "500_paper",
            "1000_paper",
            "1000_polymer",
            "1_coin",
            "5_coin",
            "10_coin",
            "20_coin"
        )
    }

    private val interpreter: Interpreter

    init {
        val options = Interpreter.Options().apply {
            setNumThreads(numThreads)
        }
        interpreter = Interpreter(loadModelFile(context, modelAssetName), options)
    }

    private fun loadModelFile(context: Context, assetName: String): MappedByteBuffer {
        val fileDescriptor = context.assets.openFd(assetName)
        FileInputStream(fileDescriptor.fileDescriptor).use { inputStream ->
            val fileChannel = inputStream.channel
            return fileChannel.map(
                FileChannel.MapMode.READ_ONLY,
                fileDescriptor.startOffset,
                fileDescriptor.declaredLength
            )
        }
    }

    fun runInference(bitmap: Bitmap, authThreshold: Float = 0.5f): InferenceResult {
        val startMs = SystemClock.elapsedRealtime()

        val resized = Bitmap.createScaledBitmap(bitmap, INPUT_SIZE, INPUT_SIZE, true)
        val inputBuffer = bitmapToInputBuffer(resized)

        val outBoxes = Array(1) { FloatArray(4) }
        val outClsLogits = Array(1) { FloatArray(CURRENCY_CLASSES.size) }
        val outAuthLogit = FloatArray(1)

        val outputs = mapOf(
            0 to outBoxes,
            1 to outClsLogits,
            2 to outAuthLogit
        )

        interpreter.runForMultipleInputsOutputs(arrayOf(inputBuffer), outputs)

        // Convert normalized [cx, cy, w, h] -> [x1, y1, x2, y2] in [0, 1]
        val cx = outBoxes[0][0]
        val cy = outBoxes[0][1]
        val w = outBoxes[0][2]
        val h = outBoxes[0][3]
        val bbox = BoundingBox(
            x1 = (cx - w / 2f).coerceIn(0f, 1f),
            y1 = (cy - h / 2f).coerceIn(0f, 1f),
            x2 = (cx + w / 2f).coerceIn(0f, 1f),
            y2 = (cy + h / 2f).coerceIn(0f, 1f)
        )

        val probs = softmax(outClsLogits[0])
        var bestIdx = 0
        for (i in 1 until probs.size) {
            if (probs[i] > probs[bestIdx]) bestIdx = i
        }

        val authProb = 1f / (1f + exp(-outAuthLogit[0]))
        val latencyMs = SystemClock.elapsedRealtime() - startMs

        return InferenceResult(
            bbox = bbox,
            label = CURRENCY_CLASSES[bestIdx],
            confidence = probs[bestIdx],
            isGenuine = authProb >= authThreshold,
            authenticityScore = authProb,
            latencyMs = latencyMs
        )
    }

    private fun bitmapToInputBuffer(bitmap: Bitmap): ByteBuffer {
        val isInt8Input = interpreter.getInputTensor(0).dataType().name == "INT8"
        val bytesPerChannel = if (isInt8Input) 1 else 4
        val buffer = ByteBuffer.allocateDirect(1 * INPUT_SIZE * INPUT_SIZE * 3 * bytesPerChannel)
        buffer.order(ByteOrder.nativeOrder())

        val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
        bitmap.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)

        for (pixel in pixels) {
            val r = (pixel shr 16) and 0xFF
            val g = (pixel shr 8) and 0xFF
            val b = pixel and 0xFF

            if (isInt8Input) {
                buffer.put((r - 128).toByte())
                buffer.put((g - 128).toByte())
                buffer.put((b - 128).toByte())
            } else {
                buffer.putFloat(r / 255f)
                buffer.putFloat(g / 255f)
                buffer.putFloat(b / 255f)
            }
        }
        buffer.rewind()
        return buffer
    }

    private fun softmax(logits: FloatArray): FloatArray {
        val maxVal = logits.maxOrNull() ?: 0f
        var sum = 0f
        val exps = FloatArray(logits.size)
        for (i in logits.indices) {
            val e = exp(logits[i] - maxVal)
            exps[i] = e
            sum += e
        }
        for (i in exps.indices) {
            exps[i] = if (sum > 0f) exps[i] / sum else 0f
        }
        return exps
    }

    fun close() {
        interpreter.close()
    }
}