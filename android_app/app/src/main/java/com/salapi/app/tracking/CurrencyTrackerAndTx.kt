package com.salapi.app.tracking

import kotlin.math.max
import kotlin.math.min
import kotlin.math.round

data class BoundingBox(
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float
)

data class TrackedItem(
    val trackId: Int,
    var label: String,
    var isGenuine: Boolean,
    var bbox: BoundingBox,
    var velX1: Float = 0f,
    var velY1: Float = 0f,
    var velX2: Float = 0f,
    var velY2: Float = 0f,
    var hits: Int = 1,
    var missed: Int = 0,
    var committedToTx: Boolean = false
) {
    fun predict(): BoundingBox = BoundingBox(
        x1 = bbox.x1 + velX1,
        y1 = bbox.y1 + velY1,
        x2 = bbox.x2 + velX2,
        y2 = bbox.y2 + velY2
    )

    fun update(newBox: BoundingBox, newLabel: String, genuine: Boolean, gain: Float = 0.6f) {
        val rX1 = newBox.x1 - bbox.x1
        val rY1 = newBox.y1 - bbox.y1
        val rX2 = newBox.x2 - bbox.x2
        val rY2 = newBox.y2 - bbox.y2

        velX1 = (1f - gain) * velX1 + gain * rX1
        velY1 = (1f - gain) * velY1 + gain * rY1
        velX2 = (1f - gain) * velX2 + gain * rX2
        velY2 = (1f - gain) * velY2 + gain * rY2

        bbox = BoundingBox(
            x1 = bbox.x1 + gain * rX1,
            y1 = bbox.y1 + gain * rY1,
            x2 = bbox.x2 + gain * rX2,
            y2 = bbox.y2 + gain * rY2
        )
        label = newLabel
        isGenuine = genuine
        hits += 1
        missed = 0
    }
}

object CurrencyValues {
    val pesoMap: Map<String, Double> = mapOf(
        "20_paper" to 20.0,
        "50_paper" to 50.0,
        "100_paper" to 100.0,
        "200_paper" to 200.0,
        "500_paper" to 500.0,
        "1000_paper" to 1000.0,
        "1000_polymer" to 1000.0,
        "1_coin" to 1.0,
        "5_coin" to 5.0,
        "10_coin" to 10.0,
        "20_coin" to 20.0
    )

    fun computeIoU(a: BoundingBox, b: BoundingBox): Float {
        val left = max(a.x1, b.x1)
        val top = max(a.y1, b.y1)
        val right = min(a.x2, b.x2)
        val bottom = min(a.y2, b.y2)

        if (right < left || bottom < top) return 0f
        val inter = (right - left) * (bottom - top)
        val areaA = max(0f, (a.x2 - a.x1) * (a.y2 - a.y1))
        val areaB = max(0f, (b.x2 - b.x1) * (b.y2 - b.y1))
        val union = areaA + areaB - inter
        return if (union > 0f) inter / union else 0f
    }
}

class CurrencySpatialTemporalTracker(
    private val iouThreshold: Float = 0.45f,
    private val minConsecutiveFrames: Int = 5,
    private val maxMissedFrames: Int = 4
) {
    private var nextId = 1
    private val tracks = mutableListOf<TrackedItem>()

    fun step(detections: List<Triple<BoundingBox, String, Boolean>>): List<TrackedItem> {
        val newlyVerified = mutableListOf<TrackedItem>()
        val matchedTrackIndices = mutableSetOf<Int>()
        val predictions = tracks.map { it.predict() }

        for ((detBox, detLabel, detGenuine) in detections) {
            var bestIoU = iouThreshold
            var bestIdx = -1

            for (idx in tracks.indices) {
                if (idx in matchedTrackIndices) continue
                val iou = CurrencyValues.computeIoU(predictions[idx], detBox)
                if (iou >= bestIoU) {
                    bestIoU = iou
                    bestIdx = idx
                }
            }

            if (bestIdx != -1) {
                val trk = tracks[bestIdx]
                trk.update(detBox, detLabel, detGenuine)
                matchedTrackIndices.add(bestIdx)
                if (trk.hits >= minConsecutiveFrames && !trk.committedToTx) {
                    trk.committedToTx = true
                    newlyVerified.add(trk)
                }
            } else {
                tracks.add(
                    TrackedItem(
                        trackId = nextId++,
                        label = detLabel,
                        isGenuine = detGenuine,
                        bbox = detBox
                    )
                )
            }
        }

        val iterator = tracks.iterator()
        var idx = 0
        while (iterator.hasNext()) {
            val trk = iterator.next()
            if (idx !in matchedTrackIndices) {
                trk.missed += 1
            }
            if (trk.missed > maxMissedFrames) {
                iterator.remove()
            }
            idx++
        }

        return newlyVerified
    }

    fun resetTracks() {
        tracks.clear()
        nextId = 1
    }
}

class TransactionEngine {
    private val countsByClass = mutableMapOf<String, Int>()
    private var counterfeitCount = 0
    private var purchaseAmount = 0.0

    fun setPurchaseAmount(amount: Double) {
        purchaseAmount = max(0.0, amount)
    }

    fun reset() {
        countsByClass.clear()
        counterfeitCount = 0
    }

    fun ingestVerified(item: TrackedItem): String {
        val readable = item.label.replace("_", " ")
        if (!item.isGenuine) {
            counterfeitCount += 1
            return "Warning: possible counterfeit $readable detected."
        }
        countsByClass[item.label] = (countsByClass[item.label] ?: 0) + 1
        val value = CurrencyValues.pesoMap[item.label] ?: 0.0
        return "Added ${formatPeso(value)} ($readable). Total is ${formatPeso(totalCash())}."
    }

    fun totalCash(): Double {
        val sum = countsByClass.entries.sumOf { (cls, count) ->
            (CurrencyValues.pesoMap[cls] ?: 0.0) * count
        }
        return round(sum * 100.0) / 100.0
    }

    fun changeDue(): Double = round((totalCash() - purchaseAmount) * 100.0) / 100.0

    fun summaryPrompt(): String {
        val total = totalCash()
        if (purchaseAmount <= 0.0) {
            return "Total cash counted: ${formatPeso(total)}."
        }
        val diff = changeDue()
        return if (diff < 0.0) {
            "Total cash: ${formatPeso(total)}. Short by ${formatPeso(-diff)} for a ${formatPeso(purchaseAmount)} purchase."
        } else {
            "Total cash: ${formatPeso(total)}. Purchase: ${formatPeso(purchaseAmount)}. Change due: ${formatPeso(diff)}."
        }
    }

    private fun formatPeso(amount: Double): String {
        return if (amount % 1.0 == 0.0) "${amount.toInt()} pesos" else "$amount pesos"
    }
}