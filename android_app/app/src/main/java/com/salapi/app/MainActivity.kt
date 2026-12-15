package com.salapi.app

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.os.Bundle
import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.salapi.app.accessibility.SpeechAndHapticsHelper
import com.salapi.app.ml.SalapiTFLiteRunner
import com.salapi.app.tracking.BoundingBox
import com.salapi.app.tracking.CurrencySpatialTemporalTracker
import com.salapi.app.tracking.TransactionEngine
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var tvStatus: TextView
    private lateinit var etPurchaseAmount: EditText
    private lateinit var speechHelper: SpeechAndHapticsHelper

    private val tracker = CurrencySpatialTemporalTracker(
        iouThreshold = 0.45f,
        minConsecutiveFrames = 5,
        maxMissedFrames = 4
    )
    private val txEngine = TransactionEngine()
    private var tfliteRunner: SalapiTFLiteRunner? = null
    private lateinit var cameraExecutor: ExecutorService

    private val cameraPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            startCamera()
        } else {
            val msg = "Camera permission is required to scan currency."
            tvStatus.text = msg
            speechHelper.speak(msg, anchorView = tvStatus)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.previewView)
        tvStatus = findViewById(R.id.tvStatus)
        etPurchaseAmount = findViewById(R.id.etPurchaseAmount)
        speechHelper = SpeechAndHapticsHelper(this)
        cameraExecutor = Executors.newSingleThreadExecutor()

        try {
            tfliteRunner = SalapiTFLiteRunner(
                context = this,
                modelAssetName = "salapi_multitask_int8.tflite"
            )
        } catch (_: Exception) {
            val msg = "Model asset not found yet; running tracker and transaction controls."
            tvStatus.text = msg
        }

        findViewById<Button>(R.id.btnSetPurchase).setOnClickListener {
            val raw = etPurchaseAmount.text.toString().trim()
            val amount = raw.toDoubleOrNull()
            if (amount != null && amount >= 0.0) {
                txEngine.setPurchaseAmount(amount)
                val msg = "Purchase amount set to ${amount.toInt()} pesos."
                tvStatus.text = msg
                speechHelper.speak(msg, anchorView = tvStatus)
            } else {
                val msg = "Enter a valid purchase amount first."
                tvStatus.text = msg
                speechHelper.speak(msg, anchorView = tvStatus)
            }
        }

        findViewById<Button>(R.id.btnSummary).setOnClickListener {
            val summary = txEngine.summaryPrompt()
            tvStatus.text = summary
            speechHelper.speak(summary, anchorView = tvStatus)
        }

        findViewById<Button>(R.id.btnResetTx).setOnClickListener {
            txEngine.reset()
            tracker.resetTracks()
            val msg = "Transaction reset. Total is 0 pesos."
            tvStatus.text = msg
            speechHelper.speak(msg, anchorView = tvStatus)
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        ) {
            startCamera()
        } else {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()

            val preview = Preview.Builder().build().also {
                it.surfaceProvider = previewView.surfaceProvider
            }

            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .also { imageAnalysis ->
                    imageAnalysis.setAnalyzer(cameraExecutor) { imageProxy ->
                        processFrame(imageProxy)
                    }
                }

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    this,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    analysis
                )
            } catch (e: Exception) {
                runOnUiThread {
                    tvStatus.text = "Camera failed to start: ${e.message}"
                }
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun processFrame(imageProxy: ImageProxy) {
        val runner = tfliteRunner
        try {
            if (runner == null) return
            val bitmap: Bitmap = imageProxy.toBitmap()
            val result = runner.runInference(bitmap)

            if (result.confidence >= 0.45f) {
                val detections = listOf(
                    Triple(
                        BoundingBox(
                            result.bbox.x1,
                            result.bbox.y1,
                            result.bbox.x2,
                            result.bbox.y2
                        ),
                        result.label,
                        result.isGenuine
                    )
                )
                val verifiedItems = tracker.step(detections)
                for (item in verifiedItems) {
                    val feedback = txEngine.ingestVerified(item)
                    runOnUiThread {
                        tvStatus.text = "$feedback (${result.latencyMs} ms)"
                        if (!item.isGenuine) {
                            speechHelper.vibrateCounterfeitWarning()
                        } else {
                            speechHelper.vibrateConfirmation()
                        }
                        speechHelper.speak(feedback, anchorView = tvStatus)
                    }
                }
            }
        } finally {
            imageProxy.close()
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        tfliteRunner?.close()
        speechHelper.shutdown()
    }
}