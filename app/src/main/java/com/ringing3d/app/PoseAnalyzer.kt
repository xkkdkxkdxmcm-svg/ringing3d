package com.ringing3d.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.media.MediaMetadataRetriever
import android.net.Uri
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import java.io.ByteArrayOutputStream
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

class AnalysisCancelled : Exception("İptal edildi")

class PoseSequence(
    val fps: Float,
    val frameCount: Int,
    val world: FloatArray,
    val image: FloatArray,
    val rootX: FloatArray,
    val rootZ: FloatArray,
    val torsoLen: Float,
    val thumbs: Array<ByteArray?>,
    val detectedRatio: Float
) {
    val duration: Float get() = if (frameCount <= 1) 0f else (frameCount - 1) / fps

    fun frameAt(t: Float): Int = (t * fps + 0.5f).toInt().coerceIn(0, frameCount - 1)

    fun sample(t: Float, outP: FloatArray, outRoot: FloatArray) {
        val f = (t * fps).coerceIn(0f, (frameCount - 1).toFloat())
        val i0 = f.toInt()
        val i1 = min(i0 + 1, frameCount - 1)
        val a = f - i0
        val b0 = i0 * 99
        val b1 = i1 * 99
        for (k in 0 until 99) outP[k] = world[b0 + k] * (1f - a) + world[b1 + k] * a
        outRoot[0] = rootX[i0] * (1f - a) + rootX[i1] * a
        outRoot[1] = rootZ[i0] * (1f - a) + rootZ[i1] * a
    }
}

object Overlay {
    private val bones = arrayOf(
        intArrayOf(11, 12), intArrayOf(11, 13), intArrayOf(13, 15), intArrayOf(12, 14), intArrayOf(14, 16),
        intArrayOf(11, 23), intArrayOf(12, 24), intArrayOf(23, 24), intArrayOf(23, 25), intArrayOf(25, 27),
        intArrayOf(27, 31), intArrayOf(24, 26), intArrayOf(26, 28), intArrayOf(28, 32), intArrayOf(7, 8),
        intArrayOf(15, 19), intArrayOf(16, 20)
    )
    private val line = Paint().apply {
        color = Color.rgb(60, 255, 120); strokeWidth = 4f; isAntiAlias = true
    }
    private val dot = Paint().apply {
        color = Color.rgb(255, 70, 70); isAntiAlias = true
    }

    fun draw(c: Canvas, n: FloatArray, offset: Int, w: Float, h: Float) {
        for (b in bones) {
            c.drawLine(
                n[offset + b[0] * 2] * w, n[offset + b[0] * 2 + 1] * h,
                n[offset + b[1] * 2] * w, n[offset + b[1] * 2 + 1] * h, line
            )
        }
        for (k in 11 until 33) {
            c.drawCircle(n[offset + k * 2] * w, n[offset + k * 2 + 1] * h, 5f, dot)
        }
    }
}

object PoseAnalyzer {

    interface Callback {
        fun onProgress(done: Int, total: Int, preview: Bitmap?)
    }

    private class Raw(val total: Int) {
        val world = FloatArray(total * 99)
        val img = FloatArray(total * 66)
        val valid = BooleanArray(total * 33)
        val det = BooleanArray(total)
        val thumbs = arrayOfNulls<ByteArray>(total)
    }

    fun analyze(
        ctx: Context,
        uri: Uri,
        targetFps: Int,
        modelAsset: String,
        cancelled: () -> Boolean,
        cb: Callback
    ): PoseSequence {
        val mmr = MediaMetadataRetriever()
        try {
            mmr.setDataSource(ctx, uri)
        } catch (e: Exception) {
            mmr.release()
            throw Exception("Video açılamadı: ${e.message}")
        }
        val durMs = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L
        if (durMs <= 0L) {
            mmr.release()
            throw Exception("Video süresi okunamadı.")
        }
        var fps = targetFps.toFloat()
        val maxFrames = 1800f
        val durSec = durMs / 1000f
        if (durSec * fps > maxFrames) fps = maxFrames / durSec
        val total = max(2, (durSec * fps).toInt())

        val landmarker: PoseLandmarker = try {
            val base = BaseOptions.builder().setModelAssetPath(modelAsset).build()
            val opts = PoseLandmarker.PoseLandmarkerOptions.builder()
                .setBaseOptions(base)
                .setRunningMode(RunningMode.VIDEO)
                .setNumPoses(1)
                .setMinPoseDetectionConfidence(0.5f)
                .setMinPosePresenceConfidence(0.5f)
                .setMinTrackingConfidence(0.5f)
                .build()
            PoseLandmarker.createFromOptions(ctx, opts)
        } catch (e: Exception) {
            mmr.release()
            throw Exception("Poz modeli yüklenemedi: ${e.message}")
        }

        val raw = Raw(total)
        var imgW = 0
        var imgH = 0
        var lastTs = -1L
        try {
            for (i in 0 until total) {
                if (cancelled()) throw AnalysisCancelled()
                val tUs = (i * 1_000_000.0 / fps).toLong()
                var work: Bitmap? = mmr.getFrameAtTime(tUs, MediaMetadataRetriever.OPTION_CLOSEST)
                if (work == null) {
                    cb.onProgress(i + 1, total, null)
                    continue
                }
                val maxSide = 960
                val sc = maxSide.toFloat() / max(work.width, work.height)
                if (sc < 1f) {
                    val scaled = Bitmap.createScaledBitmap(
                        work, max(1, (work.width * sc).toInt()), max(1, (work.height * sc).toInt()), true
                    )
                    if (scaled !== work) work.recycle()
                    work = scaled
                }
                if (work.config != Bitmap.Config.ARGB_8888) {
                    val c = work.copy(Bitmap.Config.ARGB_8888, false) ?: throw Exception("Video karesi dönüştürülemedi.")
                    work.recycle()
                    work = c
                }
                if (imgW == 0) {
                    imgW = work.width
                    imgH = work.height
                }

                var ts = (i * 1000.0 / fps).toLong()
                if (ts <= lastTs) ts = lastTs + 1
                lastTs = ts

                // DÜZELTME: MediaPipe, close() çağrılınca verdiğimiz bitmap'i siliyor.
                // Bu yüzden ona kareden bir KOPYA veriyoruz, asıl kare (work) sağlam kalıyor.
                val mpBmp = work.copy(Bitmap.Config.ARGB_8888, false)
                    ?: throw Exception("Video karesi kopyalanamadı.")
                val mpImage = BitmapImageBuilder(mpBmp).build()
                val res = landmarker.detectForVideo(mpImage, ts)
                mpImage.close()

                val wl = res.worldLandmarks()
                val nl = res.landmarks()
                if (wl.size > 0 && nl.size > 0 && wl[0].size >= 33 && nl[0].size >= 33) {
                    val w0 = wl[0]
                    val n0 = nl[0]
                    raw.det[i] = true
                    for (k in 0 until 33) {
                        val a = w0[k]
                        val b = n0[k]
                        val o = (i * 33 + k) * 3
                        raw.world[o] = a.x()
                        raw.world[o + 1] = -a.y()
                        raw.world[o + 2] = -a.z()
                        raw.img[(i * 33 + k) * 2] = b.x()
                        raw.img[(i * 33 + k) * 2 + 1] = b.y()
                        val vis = b.visibility().orElse(0.5f)
                        raw.valid[i * 33 + k] = vis >= 0.2f
                    }
                }

                val ts2 = 320f / max(work.width, work.height)
                val th: Bitmap = if (ts2 < 1f) {
                    Bitmap.createScaledBitmap(
                        work, max(1, (work.width * ts2).toInt()), max(1, (work.height * ts2).toInt()), true
                    )
                } else work
                val bos = ByteArrayOutputStream()
                th.compress(Bitmap.CompressFormat.JPEG, 82, bos)
                raw.thumbs[i] = bos.toByteArray()

                var preview: Bitmap? = null
                if (i % 2 == 0) {
                    preview = th.copy(Bitmap.Config.ARGB_8888, true)
                    if (preview != null && raw.det[i]) {
                        Overlay.draw(Canvas(preview), raw.img, i * 66, preview.width.toFloat(), preview.height.toFloat())
                    }
                }
                if (th !== work) th.recycle()
                work.recycle()
                cb.onProgress(i + 1, total, preview)
            }
        } finally {
            landmarker.close()
            mmr.release()
        }

        if (imgW == 0) throw Exception("Videodan hiç kare okunamadı.")
        var detCount = 0
        for (d in raw.det) if (d) detCount++
        if (detCount < max(3, total / 20)) {
            throw Exception("Videoda insan bulunamadı (algılanan kare: $detCount/$total). Kişi tam görünmeli.")
        }
        return build(raw, fps, imgW, imgH, detCount)
    }

    private fun build(raw: Raw, fps: Float, imgW: Int, imgH: Int, detCount: Int): PoseSequence {
        val n = raw.total
        val sigma = max(1f, 0.06f * fps)
        fillGaps(raw.world, raw.valid, n, 3)
        fillGaps(raw.img, raw.valid, n, 2)
        smooth(raw.world, n, 33, 3, sigma)
        smooth(raw.img, n, 33, 2, sigma)

        val tl = ArrayList<Float>()
        for (f in 0 until n) {
            if (!raw.valid[f * 33 + 11] || !raw.valid[f * 33 + 23]) continue
            val w = raw.world
            val sx = (w[(f * 33 + 11) * 3] + w[(f * 33 + 12) * 3]) * 0.5f - (w[(f * 33 + 23) * 3] + w[(f * 33 + 24) * 3]) * 0.5f
            val sy = (w[(f * 33 + 11) * 3 + 1] + w[(f * 33 + 12) * 3 + 1]) * 0.5f - (w[(f * 33 + 23) * 3 + 1] + w[(f * 33 + 24) * 3 + 1]) * 0.5f
            val sz = (w[(f * 33 + 11) * 3 + 2] + w[(f * 33 + 12) * 3 + 2]) * 0.5f - (w[(f * 33 + 23) * 3 + 2] + w[(f * 33 + 24) * 3 + 2]) * 0.5f
            val len = Math.sqrt((sx * sx + sy * sy + sz * sz).toDouble()).toFloat()
            if (len > 0.1f) tl.add(len)
        }
        tl.sort()
        val torso = if (tl.isEmpty()) 0.5f else tl[tl.size / 2]

        val segs = arrayOf(
            intArrayOf(11, 23), intArrayOf(12, 24), intArrayOf(23, 25), intArrayOf(24, 26), intArrayOf(25, 27),
            intArrayOf(26, 28), intArrayOf(11, 13), intArrayOf(12, 14), intArrayOf(11, 12), intArrayOf(23, 24)
        )
        val scale = FloatArray(n) { Float.NaN }
        for (f in 0 until n) {
            var sImg = 0f
            var sW = 0f
            for (s in segs) {
                val a = f * 33 + s[0]
                val b = f * 33 + s[1]
                sImg += hypot(
                    (raw.img[a * 2] - raw.img[b * 2]) * imgW,
                    (raw.img[a * 2 + 1] - raw.img[b * 2 + 1]) * imgH
                )
                sW += hypot(raw.world[a * 3] - raw.world[b * 3], raw.world[a * 3 + 1] - raw.world[b * 3 + 1])
            }
            if (sW > 0.05f && sImg > 1f) scale[f] = sImg / sW
        }
        var firstOk = -1
        for (f in 0 until n) if (!scale[f].isNaN()) { firstOk = f; break }
        val rootX = FloatArray(n)
        val rootZ = FloatArray(n)
        if (firstOk >= 0) {
            var prev = scale[firstOk]
            for (f in 0 until n) {
                if (scale[f].isNaN()) scale[f] = prev else prev = scale[f]
            }
            val focal = 0.87f * max(imgW, imgH)
            val xs = FloatArray(n)
            val ds = FloatArray(n)
            for (f in 0 until n) {
                val hx = (raw.img[(f * 33 + 23) * 2] + raw.img[(f * 33 + 24) * 2]) * 0.5f * imgW
                xs[f] = (hx - imgW * 0.5f) / scale[f]
                ds[f] = focal / scale[f]
            }
            val refN = min(5, n)
            var x0 = 0f
            var d0 = 0f
            for (f in 0 until refN) { x0 += xs[f]; d0 += ds[f] }
            x0 /= refN
            d0 /= refN
            for (f in 0 until n) {
                rootX[f] = (xs[f] - x0).coerceIn(-15f, 15f)
                rootZ[f] = (d0 - ds[f]).coerceIn(-15f, 15f)
            }
            smooth(rootX, n, 1, 1, max(1.5f, 0.15f * fps))
            smooth(rootZ, n, 1, 1, max(2f, 0.25f * fps))
        }

        return PoseSequence(fps, n, raw.world, raw.img, rootX, rootZ, torso, raw.thumbs, detCount.toFloat() / n)
    }

    private fun fillGaps(arr: FloatArray, valid: BooleanArray, frames: Int, comps: Int) {
        val prev = IntArray(frames)
        val next = IntArray(frames)
        for (k in 0 until 33) {
            var last = -1
            for (f in 0 until frames) {
                if (valid[f * 33 + k]) last = f
                prev[f] = last
            }
            last = -1
            for (f in frames - 1 downTo 0) {
                if (valid[f * 33 + k]) last = f
                next[f] = last
            }
            for (f in 0 until frames) {
                if (valid[f * 33 + k]) continue
                val p = prev[f]
                val q = next[f]
                for (c in 0 until comps) {
                    val o = (f * 33 + k) * comps + c
                    arr[o] = when {
                        p >= 0 && q >= 0 -> {
                            val t = (f - p).toFloat() / (q - p).toFloat()
                            val a = arr[(p * 33 + k) * comps + c]
                            val b = arr[(q * 33 + k) * comps + c]
                            a + (b - a) * t
                        }
                        p >= 0 -> arr[(p * 33 + k) * comps + c]
                        q >= 0 -> arr[(q * 33 + k) * comps + c]
                        else -> 0f
                    }
                }
            }
        }
    }

    private fun smooth(arr: FloatArray, frames: Int, points: Int, comps: Int, sigma: Float) {
        val r = max(1, ceil(sigma * 2.5f).toInt())
        val kern = FloatArray(2 * r + 1) { val d = (it - r).toFloat(); exp(-(d * d) / (2f * sigma * sigma)) }
        val series = FloatArray(frames)
        val outS = FloatArray(frames)
        for (p in 0 until points) {
            for (c in 0 until comps) {
                for (f in 0 until frames) series[f] = arr[(f * points + p) * comps + c]
                for (f in 0 until frames) {
                    var s = 0f
                    var ws = 0f
                    for (d in -r..r) {
                        val g = f + d
                        if (g < 0 || g >= frames) continue
                        val w = kern[d + r]
                        s += w * series[g]
                        ws += w
                    }
                    outS[f] = s / ws
                }
                for (f in 0 until frames) arr[(f * points + p) * comps + c] = outS[f]
            }
        }
    }
}
