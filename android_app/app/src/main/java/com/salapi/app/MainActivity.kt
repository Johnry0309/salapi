package com.salapi.app

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import android.os.SystemClock
import android.speech.RecognizerIntent
import android.text.InputType
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.ImageButton
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.salapi.app.accessibility.SpeechAndHapticsHelper
import com.salapi.app.tracking.BoundingBox
import com.salapi.app.tracking.CurrencySpatialTemporalTracker
import com.salapi.app.tracking.CurrencyValues
import com.salapi.app.tracking.TrackedItem
import com.salapi.app.tracking.TransactionEngine
import com.salapi.app.vision.BanknoteDetector
import com.salapi.app.vision.PendingModelBanknoteDetector
import java.text.NumberFormat
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.abs

class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var btnTorch: ImageButton
    private lateinit var tvAuthenticityBadge: TextView
    private lateinit var tvTotalValue: TextView
    private lateinit var tvTotalSubLabel: TextView
    private lateinit var tvTransactionSummary: TextView
    private lateinit var btnSpeakTotal: Button
    private lateinit var btnTransact: Button
    private lateinit var btnHistory: Button

    private lateinit var speechHelper: SpeechAndHapticsHelper
    private lateinit var detector: BanknoteDetector
    private val analysisExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private var lastAnalyzedMs = 0L
    private val minFrameIntervalMs = 120L

    private val tracker = CurrencySpatialTemporalTracker(
        iouThreshold = 0.45f,
        minConsecutiveFrames = 5,
        maxMissedFrames = 4
    )
    private val txEngine = TransactionEngine()

    private var camera: Camera? = null
    private var isTorchOn = false

    private val scanHistory = mutableListOf<ScanEntry>()
    private var purchaseAmount: Double? = null
    private var activePurchaseInput: EditText? = null
    private var demoCycleIndex = 0

    private val pesoFormat: NumberFormat by lazy {
        NumberFormat.getCurrencyInstance(Locale("en", "PH")).apply {
            maximumFractionDigits = 2
            minimumFractionDigits = 2
        }
    }

    private val cameraPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) {
                startCamera()
            } else {
                updateStatusBadge("CAMERA PERMISSION REQUIRED", isAlert = true)
                speechHelper.speak("Camera permission is required to scan currency.", anchorView = tvAuthenticityBadge)
            }
        }

    private val voiceInputLauncher =
        registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
            if (result.resultCode == RESULT_OK) {
                val matches = result.data?.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS)
                val spokenText = matches?.firstOrNull().orEmpty()
                val parsedAmount = spokenText.replace(Regex("[^0-9.]"), "").toDoubleOrNull()
                if (parsedAmount != null && parsedAmount > 0.0) {
                    activePurchaseInput?.setText(parsedAmount.toString())
                    applyPurchaseAmount(parsedAmount)
                } else {
                    speechHelper.speak("Could not read a peso amount from speech.", anchorView = tvAuthenticityBadge)
                }
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        speechHelper = SpeechAndHapticsHelper(this)
        detector = PendingModelBanknoteDetector()
        bindViews()
        setupListeners()
        updateStatusBadge("READY — ALIGN BANKNOTE IN FRAME", isAlert = false)
        refreshUi()
        ensureCameraPermissionAndStart()
    }

    override fun onDestroy() {
        detector.close()
        analysisExecutor.shutdown()
        speechHelper.shutdown()
        super.onDestroy()
    }

    private fun bindViews() {
        previewView = findViewById(R.id.previewView)
        btnTorch = findViewById(R.id.btnTorch)
        tvAuthenticityBadge = findViewById(R.id.tvAuthenticityBadge)
        tvTotalValue = findViewById(R.id.tvTotalValue)
        tvTotalSubLabel = findViewById(R.id.tvTotalSubLabel)
        tvTransactionSummary = findViewById(R.id.tvTransactionSummary)
        btnSpeakTotal = findViewById(R.id.btnSpeakTotal)
        btnTransact = findViewById(R.id.btnTransact)
        btnHistory = findViewById(R.id.btnHistory)
    }

    private fun setupListeners() {
        btnTorch.setOnClickListener {
            val cam = camera ?: return@setOnClickListener
            isTorchOn = !isTorchOn
            cam.cameraControl.enableTorch(isTorchOn)
            speechHelper.vibrateConfirmation()
            speechHelper.speak(
                if (isTorchOn) "Flashlight on" else "Flashlight off",
                anchorView = btnTorch
            )
        }

        btnSpeakTotal.setOnClickListener {
            speechHelper.vibrateConfirmation()
            speechHelper.speak(txEngine.summaryPrompt(), anchorView = tvTotalValue)
        }

        btnSpeakTotal.setOnLongClickListener {
            simulateTrackedBanknoteScan()
            true
        }

        btnTransact.setOnClickListener {
            speechHelper.vibrateConfirmation()
            showTransactDialog()
        }

        btnHistory.setOnClickListener {
            speechHelper.vibrateConfirmation()
            showHistoryDialog()
        }
    }

    private fun ensureCameraPermissionAndStart() {
        val granted = ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        if (granted) {
            startCamera()
        } else {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val cameraProvider = providerFuture.get()
            val preview = Preview.Builder().build().also {
                it.surfaceProvider = previewView.surfaceProvider
            }

            val imageAnalysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .also { analyzer ->
                    analyzer.setAnalyzer(analysisExecutor) { imageProxy ->
                        try {
                            val now = SystemClock.elapsedRealtime()
                            if (now - lastAnalyzedMs >= minFrameIntervalMs) {
                                lastAnalyzedMs = now
                                val detections = detector.detect(imageProxy)
                                if (detections.isNotEmpty()) {
                                    runOnUiThread { onFrameDetections(detections) }
                                }
                            }
                        } finally {
                            imageProxy.close()
                        }
                    }
                }

            try {
                cameraProvider.unbindAll()
                camera = cameraProvider.bindToLifecycle(
                    this,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    imageAnalysis
                )
            } catch (_: Exception) {
                updateStatusBadge("CAMERA UNAVAILABLE ON DEVICE", isAlert = true)
            }
        }, ContextCompat.getMainExecutor(this))
    }

    fun onFrameDetections(detections: List<Triple<BoundingBox, String, Boolean>>) {
        val newlyVerified = tracker.step(detections)
        for (item in newlyVerified) {
            handleVerifiedItem(item)
        }
    }

    private fun handleVerifiedItem(item: TrackedItem) {
        val speechMessage = txEngine.ingestVerified(item)
        val denomination = CurrencyValues.pesoMap[item.label] ?: 0.0
        val readable = item.label.replace("_", " ").uppercase(Locale.US)

        if (!item.isGenuine) {
            scanHistory.add(ScanEntry(denomination, "SUSPECT: $readable", isSuspect = true))
            updateStatusBadge("WARNING — SUSPECT $readable", isAlert = true)
            speechHelper.vibrateCounterfeitWarning()
        } else {
            scanHistory.add(ScanEntry(denomination, "GENUINE: $readable", isSuspect = false))
            updateStatusBadge("VERIFIED — $readable", isAlert = false)
            speechHelper.vibrateConfirmation()
        }

        refreshUi()
        speechHelper.speak(speechMessage, anchorView = tvAuthenticityBadge)
    }

    private fun simulateTrackedBanknoteScan() {
        val samples = listOf(
            Triple(BoundingBox(0.15f, 0.20f, 0.85f, 0.65f), "100_paper", true),
            Triple(BoundingBox(0.16f, 0.21f, 0.84f, 0.64f), "500_paper", true),
            Triple(BoundingBox(0.14f, 0.19f, 0.86f, 0.66f), "1000_paper", false)
        )
        val sample = samples[demoCycleIndex % samples.size]
        demoCycleIndex++

        tracker.resetTracks()
        repeat(5) {
            onFrameDetections(listOf(sample))
        }
    }

    private fun applyPurchaseAmount(amount: Double) {
        purchaseAmount = amount
        txEngine.setPurchaseAmount(amount)
        refreshUi()
        speechHelper.vibrateConfirmation()
        speechHelper.speak(txEngine.summaryPrompt(), anchorView = tvTransactionSummary)
    }

    private fun showTransactDialog() {
        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(48, 32, 48, 16)
        }

        val input = EditText(this).apply {
            hint = "Enter purchase amount (e.g. 120)"
            inputType = InputType.TYPE_CLASS_NUMBER or InputType.TYPE_NUMBER_FLAG_DECIMAL
            textSize = 22f
            purchaseAmount?.let { setText(it.toString()) }
        }
        activePurchaseInput = input
        container.addView(input)

        val btnVoice = Button(this).apply {
            text = "SPEAK AMOUNT"
            textSize = 16f
            setOnClickListener {
                val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                    putExtra(
                        RecognizerIntent.EXTRA_LANGUAGE_MODEL,
                        RecognizerIntent.LANGUAGE_MODEL_FREE_FORM
                    )
                    putExtra(RecognizerIntent.EXTRA_PROMPT, "Say the purchase amount in pesos")
                }
                voiceInputLauncher.launch(intent)
            }
        }
        container.addView(btnVoice)

        AlertDialog.Builder(this)
            .setTitle("Transact (Purchase Amount)")
            .setView(container)
            .setPositiveButton("Set Purchase") { _, _ ->
                val value = input.text.toString().toDoubleOrNull()
                if (value != null && value > 0.0) {
                    applyPurchaseAmount(value)
                }
            }
            .setNeutralButton("Clear Purchase") { _, _ ->
                purchaseAmount = null
                txEngine.setPurchaseAmount(0.0)
                refreshUi()
                speechHelper.speak("Purchase cleared.", anchorView = tvAuthenticityBadge)
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun showHistoryDialog() {
        val summaryLines = if (scanHistory.isEmpty()) {
            arrayOf("No bills scanned yet.")
        } else {
            scanHistory.mapIndexed { idx, item ->
                "#${idx + 1}: ${formatPesos(item.amount)} (${item.status})"
            }.toTypedArray()
        }

        AlertDialog.Builder(this)
            .setTitle("Scan History (${scanHistory.size})")
            .setItems(summaryLines, null)
            .setPositiveButton("Clear Scans") { _, _ ->
                scanHistory.clear()
                purchaseAmount = null
                txEngine.reset()
                txEngine.setPurchaseAmount(0.0)
                tracker.resetTracks()
                updateStatusBadge("READY — ALIGN BANKNOTE IN FRAME", isAlert = false)
                refreshUi()
                speechHelper.vibrateConfirmation()
                speechHelper.speak("Scan history and transaction cleared.", anchorView = tvAuthenticityBadge)
            }
            .setNegativeButton("Close", null)
            .show()
    }

    private fun refreshUi() {
        val total = txEngine.totalCash()
        tvTotalValue.text = formatPesos(total)
        btnHistory.text = "HISTORY (${scanHistory.size})"

        val purchase = purchaseAmount
        if (purchase != null && purchase > 0.0) {
            val change = txEngine.changeDue()
            tvTransactionSummary.visibility = View.VISIBLE
            tvTransactionSummary.text = if (change >= 0.0) {
                "Buy: ${formatPesos(purchase)}  |  Change: ${formatPesos(change)}"
            } else {
                "Buy: ${formatPesos(purchase)}  |  Short: ${formatPesos(abs(change))}"
            }
        } else {
            tvTransactionSummary.visibility = View.GONE
            tvTransactionSummary.text = ""
        }
    }

    private fun updateStatusBadge(text: String, isAlert: Boolean) {
        tvAuthenticityBadge.text = text
        tvAuthenticityBadge.setTextColor(
            ContextCompat.getColor(
                this,
                if (isAlert) android.R.color.holo_red_light else android.R.color.white
            )
        )
    }

    private fun formatPesos(amount: Double): String = pesoFormat.format(amount)

    data class ScanEntry(
        val amount: Double,
        val status: String,
        val isSuspect: Boolean
    )
}