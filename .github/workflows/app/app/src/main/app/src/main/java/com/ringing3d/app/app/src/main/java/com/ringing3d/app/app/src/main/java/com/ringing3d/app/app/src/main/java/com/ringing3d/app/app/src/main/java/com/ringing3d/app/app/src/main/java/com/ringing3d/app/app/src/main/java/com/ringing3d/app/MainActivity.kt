package com.ringing3d.app

import android.app.Activity
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.net.Uri
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.OpenableColumns
import android.view.Gravity
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.Button
import android.widget.CheckBox
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.SeekBar
import android.widget.TextView

class MainActivity : Activity(), ModelRenderer.Listener {

    private companion object {
        const val REQ_FBX = 101
        const val REQ_TEX = 102
        const val REQ_VID = 103
        const val POSE_MODEL = "pose_landmarker_heavy.task"
    }

    private val ui = Handler(Looper.getMainLooper())
    private lateinit var glView: GLSurfaceView
    private lateinit var renderer: ModelRenderer
    private lateinit var statusTv: TextView
    private lateinit var progress: ProgressBar
    private lateinit var pip: ImageView
    private lateinit var seek: SeekBar
    private lateinit var bFbx: Button
    private lateinit var bTex: Button
    private lateinit var bVid: Button
    private lateinit var bAnalyze: Button
    private lateinit var bPlay: Button

    private var fbxBytes: ByteArray? = null
    private val extraTex = HashMap<String, ByteArray>()
    private var videoUri: Uri? = null
    private var sequence: PoseSequence? = null
    private var seekTracking = false
    private var lastPipFrame = -1

    @Volatile private var cancelFlag = false
    @Volatile private var busy = false

    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()

    private fun makeButton(label: String, onClick: () -> Unit): Button {
        val b = Button(this)
        b.text = label
        b.isAllCaps = false
        b.textSize = 13f
        b.setOnClickListener { onClick() }
        return b
    }

    private fun row(vararg views: View): LinearLayout {
        val r = LinearLayout(this)
        r.orientation = LinearLayout.HORIZONTAL
        for (v in views) r.addView(v, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        return r
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        renderer = ModelRenderer(this)
        glView = GLSurfaceView(this)
        glView.setEGLContextClientVersion(3)
        glView.setEGLConfigChooser(8, 8, 8, 8, 24, 0)
        glView.setRenderer(renderer)
        glView.renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY

        val scaleDetector = ScaleGestureDetector(this, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(detector: ScaleGestureDetector): Boolean {
                renderer.zoom(detector.scaleFactor)
                return true
            }
        })
        var lx = 0f
        var ly = 0f
        glView.setOnTouchListener { _, ev ->
            scaleDetector.onTouchEvent(ev)
            if (ev.pointerCount == 1 && !scaleDetector.isInProgress) {
                when (ev.actionMasked) {
                    MotionEvent.ACTION_DOWN -> {
                        lx = ev.x; ly = ev.y
                    }
                    MotionEvent.ACTION_MOVE -> {
                        renderer.orbit(ev.x - lx, ev.y - ly)
                        lx = ev.x; ly = ev.y
                    }
                }
            } else {
                lx = ev.x; ly = ev.y
            }
            true
        }

        val root = FrameLayout(this)
        root.setBackgroundColor(Color.BLACK)
        root.addView(glView, FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT))

        pip = ImageView(this)
        pip.adjustViewBounds = true
        pip.scaleType = ImageView.ScaleType.FIT_CENTER
        pip.setBackgroundColor(Color.argb(160, 0, 0, 0))
        pip.visibility = View.GONE
        val pipLp = FrameLayout.LayoutParams(dp(150), ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.TOP or Gravity.START)
        pipLp.setMargins(dp(8), dp(8), 0, 0)
        root.addView(pip, pipLp)

        val panel = LinearLayout(this)
        panel.orientation = LinearLayout.VERTICAL
        panel.setBackgroundColor(Color.argb(185, 10, 12, 16))
        panel.setPadding(dp(8), dp(6), dp(8), dp(6))

        statusTv = TextView(this)
        statusTv.setTextColor(Color.WHITE)
        statusTv.textSize = 13f
        statusTv.maxLines = 5
        statusTv.text = "1) FBX modelini seç   2) Videoyu seç   3) Analiz Et"
        panel.addView(statusTv)

        progress = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal)
        progress.visibility = View.GONE
        panel.addView(progress, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))

        bFbx = makeButton("FBX Model") { pick("*/*", REQ_FBX, false) }
        bTex = makeButton("Doku (ops.)") { pick("image/*", REQ_TEX, true) }
        bVid = makeButton("Video Seç") { pick("video/*", REQ_VID, false) }
        panel.addView(row(bFbx, bTex, bVid))

        bAnalyze = makeButton("Analiz Et") { onAnalyzeClicked() }
        bPlay = makeButton("Oynat") { togglePlay() }
        val chk = CheckBox(this)
        chk.text = "Konum takibi"
        chk.setTextColor(Color.WHITE)
        chk.isChecked = true
        chk.setOnCheckedChangeListener { _, checked -> renderer.useRoot = checked }
        panel.addView(row(bAnalyze, bPlay, chk))

        seek = SeekBar(this)
        seek.max = 1000
        seek.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(sb: SeekBar?, p: Int, fromUser: Boolean) {
                if (fromUser) {
                    val s = sequence ?: return
                    renderer.seekTo(p / 1000f * s.duration)
                }
            }

            override fun onStartTrackingTouch(sb: SeekBar?) {
                seekTracking = true
            }

            override fun onStopTrackingTouch(sb: SeekBar?) {
                seekTracking = false
            }
        })
        panel.addView(seek, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))

        root.addView(panel, FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM))
        setContentView(root)
    }

    override fun onResume() {
        super.onResume()
        glView.onResume()
    }

    override fun onPause() {
        glView.onPause()
        super.onPause()
    }

    override fun onDestroy() {
        cancelFlag = true
        super.onDestroy()
    }

    private fun status(s: String) {
        statusTv.text = s
    }

    private fun setBusy(b: Boolean, analyzing: Boolean = false) {
        busy = b
        bFbx.isEnabled = !b
        bTex.isEnabled = !b
        bVid.isEnabled = !b
        bAnalyze.isEnabled = !b || analyzing
        bAnalyze.text = if (analyzing) "İptal" else "Analiz Et"
        progress.visibility = if (b) View.VISIBLE else View.GONE
        progress.isIndeterminate = b && !analyzing
        if (b) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        else window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    }

    private fun pick(mime: String, req: Int, multi: Boolean) {
        val i = Intent(Intent.ACTION_OPEN_DOCUMENT)
        i.addCategory(Intent.CATEGORY_OPENABLE)
        i.type = mime
        if (multi) i.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true)
        @Suppress("DEPRECATION")
        startActivityForResult(i, req)
    }

    private fun displayName(u: Uri): String {
        try {
            contentResolver.query(u, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                if (c.moveToFirst()) {
                    val n = c.getString(0)
                    if (n != null) return n
                }
            }
        } catch (e: Exception) {
            // yoksay
        }
        return u.lastPathSegment ?: "dosya"
    }

    @Suppress("DEPRECATION", "OVERRIDE_DEPRECATION")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (resultCode != RESULT_OK || data == null) return
        when (requestCode) {
            REQ_FBX -> {
                val u = data.data ?: return
                loadFbx(u)
            }
            REQ_TEX -> {
                val list = ArrayList<Uri>()
                val clip = data.clipData
                if (clip != null) {
                    for (k in 0 until clip.itemCount) list.add(clip.getItemAt(k).uri)
                } else {
                    val u = data.data
                    if (u != null) list.add(u)
                }
                loadTextures(list)
            }
            REQ_VID -> {
                val u = data.data ?: return
                videoUri = u
                status("Video seçildi: ${displayName(u)}\nŞimdi 'Analiz Et'e bas.")
            }
        }
    }

    private fun loadFbx(uri: Uri) {
        setBusy(true)
        status("FBX okunuyor: ${displayName(uri)}")
        Thread {
            try {
                val bytes = contentResolver.openInputStream(uri)?.use { it.readBytes() }
                    ?: throw Exception("Dosya açılamadı.")
                fbxBytes = bytes
                buildScene(bytes)
            } catch (e: Throwable) {
                ui.post {
                    status("FBX hatası: ${e.message ?: e.javaClass.simpleName}")
                    setBusy(false)
                }
            }
        }.start()
    }

    private fun loadTextures(uris: List<Uri>) {
        if (uris.isEmpty()) return
        setBusy(true)
        status("Dokular okunuyor...")
        Thread {
            try {
                for (u in uris) {
                    val name = displayName(u).replace('\\', '/').substringAfterLast('/').lowercase()
                    val bytes = contentResolver.openInputStream(u)?.use { it.readBytes() } ?: continue
                    extraTex[name] = bytes
                }
                val fb = fbxBytes
                if (fb != null) {
                    buildScene(fb)
                } else {
                    ui.post {
                        status("${extraTex.size} doku hazır. Şimdi FBX modelini seç.")
                        setBusy(false)
                    }
                }
            } catch (e: Throwable) {
                ui.post {
                    status("Doku hatası: ${e.message ?: e.javaClass.simpleName}")
                    setBusy(false)
                }
            }
        }.start()
    }

    private fun buildScene(bytes: ByteArray) {
        val sc = FbxLoad.load(bytes, HashMap(extraTex))
        var rt: Retargeter? = null
        var warn = ""
        try {
            rt = Retargeter(sc.skeleton)
        } catch (e: RigException) {
            warn = "\n⚠ " + (e.message ?: "İskelet tanınamadı")
        }
        val finalRt = rt
        val msg = "Model hazır: ${sc.info}\n" + (finalRt?.summary ?: "") + warn
        ui.post {
            renderer.setModel(sc, finalRt)
            status(msg)
            setBusy(false)
        }
    }

    private fun onAnalyzeClicked() {
        if (busy) {
            cancelFlag = true
            return
        }
        val uri = videoUri
        if (uri == null) {
            status("Önce 'Video Seç' ile bir video seç.")
            return
        }
        cancelFlag = false
        renderer.playing = false
        bPlay.text = "Oynat"
        setBusy(true, true)
        progress.max = 100
        progress.progress = 0
        status("Poz modeli hazırlanıyor...")
        Thread {
            try {
                val seq = PoseAnalyzer.analyze(
                    applicationContext, uri, 30, POSE_MODEL, { cancelFlag },
                    object : PoseAnalyzer.Callback {
                        override fun onProgress(done: Int, total: Int, preview: Bitmap?) {
                            ui.post {
                                progress.max = total
                                progress.progress = done
                                status("Video taranıyor: $done / $total kare")
                                if (preview != null) {
                                    pip.visibility = View.VISIBLE
                                    pip.setImageBitmap(preview)
                                }
                            }
                        }
                    }
                )
                ui.post {
                    sequence = seq
                    lastPipFrame = -1
                    renderer.setSequence(seq)
                    renderer.playing = true
                    bPlay.text = "Duraklat"
                    val pct = (seq.detectedRatio * 100).toInt()
                    status("Analiz bitti: ${seq.frameCount} kare, %$pct karede insan bulundu.\n" +
                        if (renderer.hasModel()) "Animasyon oynuyor." else "Şimdi FBX modelini seç.")
                    setBusy(false)
                }
            } catch (e: AnalysisCancelled) {
                ui.post {
                    status("Analiz iptal edildi.")
                    setBusy(false)
                }
            } catch (e: Throwable) {
                ui.post {
                    status("Analiz hatası: ${e.message ?: e.javaClass.simpleName}")
                    setBusy(false)
                }
            }
        }.start()
    }

    private fun togglePlay() {
        if (sequence == null) {
            status("Önce bir video analiz et.")
            return
        }
        val p = !renderer.playing
        renderer.playing = p
        bPlay.text = if (p) "Duraklat" else "Oynat"
    }

    override fun onTime(t: Float, duration: Float) {
        ui.post {
            if (!seekTracking && duration > 0f) seek.progress = (t / duration * 1000f).toInt().coerceIn(0, 1000)
            updatePip(t)
        }
    }

    override fun onGlError(msg: String) {
        ui.post { status(msg) }
    }

    private fun updatePip(t: Float) {
        val s = sequence ?: return
        val f = s.frameAt(t)
        if (f == lastPipFrame) return
        lastPipFrame = f
        var k = f
        while (k >= 0 && s.thumbs[k] == null) k--
        if (k < 0) return
        val jpg = s.thumbs[k] ?: return
        val opts = BitmapFactory.Options()
        opts.inMutable = true
        opts.inPreferredConfig = Bitmap.Config.ARGB_8888
        val bmp = BitmapFactory.decodeByteArray(jpg, 0, jpg.size, opts) ?: return
        Overlay.draw(Canvas(bmp), s.image, f * 66, bmp.width.toFloat(), bmp.height.toFloat())
        pip.visibility = View.VISIBLE
        pip.setImageBitmap(bmp)
    }
}
