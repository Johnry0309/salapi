package com.salapi.app.vision

import androidx.camera.core.ImageProxy
import com.salapi.app.tracking.BoundingBox

/**
 * Contract for any banknote detector (placeholder now, TFLite + OpenCV/TFLite runner later).
 * Return list of Triple(normalizedBoundingBox_0_to_1, classLabel, isGenuine).
 */
interface BanknoteDetector {
    fun detect(image: ImageProxy): List<Triple<BoundingBox, String, Boolean>>
    fun close() {}
}

/**
 * Safe placeholder while model training is pending: inspects frame lifecycle without
 * emitting false currency detections. Replace with TFLiteBanknoteDetector once trained.
 */
class PendingModelBanknoteDetector : BanknoteDetector {
    override fun detect(image: ImageProxy): List<Triple<BoundingBox, String, Boolean>> {
        // TODO: Preprocess image.toBitmap() / YUV plane for your trained TFLite model
        // and return matching labels from CurrencyValues.pesoMap (e.g., "100_paper", "1000_polymer").
        return emptyList()
    }
}