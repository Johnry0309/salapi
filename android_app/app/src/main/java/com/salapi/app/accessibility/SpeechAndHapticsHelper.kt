package com.salapi.app.accessibility

import android.content.Context
import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.speech.tts.TextToSpeech
import android.view.View
import java.util.Locale

class SpeechAndHapticsHelper(private val context: Context) {

    private var tts: TextToSpeech? = null
    private var isReady = false
    private var pendingMessage: Pair<String, Boolean>? = null

    private val vibrator: Vibrator? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        val manager = context.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager
        manager?.defaultVibrator
    } else {
        @Suppress("DEPRECATION")
        context.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
    }

    init {
        tts = TextToSpeech(context.applicationContext) { status ->
            if (status == TextToSpeech.SUCCESS) {
                val phResult = tts?.setLanguage(Locale("en", "PH"))
                if (phResult == TextToSpeech.LANG_MISSING_DATA || phResult == TextToSpeech.LANG_NOT_SUPPORTED) {
                    val usResult = tts?.setLanguage(Locale.US)
                    if (usResult == TextToSpeech.LANG_MISSING_DATA || usResult == TextToSpeech.LANG_NOT_SUPPORTED) {
                        tts?.setLanguage(Locale.getDefault())
                    }
                }
                tts?.setSpeechRate(1.0f)
                tts?.setPitch(1.0f)
                isReady = true

                pendingMessage?.let { (msg, flush) ->
                    pendingMessage = null
                    speakInternal(msg, flush)
                }
            }
        }
    }

    fun speak(message: String, flushQueue: Boolean = true, anchorView: View? = null) {
        if (isReady) {
            speakInternal(message, flushQueue)
        } else {
            pendingMessage = message to flushQueue
        }
        anchorView?.announceForAccessibility(message)
    }

    private fun speakInternal(message: String, flushQueue: Boolean) {
        val mode = if (flushQueue) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
        tts?.speak(message, mode, null, "SALAPI_UTTERANCE_${System.nanoTime()}")
    }

    fun vibrateConfirmation() {
        vibratePattern(longArrayOf(0, 70))
    }

    fun vibrateCounterfeitWarning() {
        // Three sharp pulses to alert partially visually impaired users immediately
        vibratePattern(longArrayOf(0, 180, 90, 180, 90, 260))
    }

    private fun vibratePattern(timings: LongArray) {
        val vib = vibrator ?: return
        if (!vib.hasVibrator()) return

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            vib.vibrate(VibrationEffect.createWaveform(timings, -1))
        } else {
            @Suppress("DEPRECATION")
            vib.vibrate(timings, -1)
        }
    }

    fun shutdown() {
        pendingMessage = null
        tts?.stop()
        tts?.shutdown()
        tts = null
        isReady = false
    }
}