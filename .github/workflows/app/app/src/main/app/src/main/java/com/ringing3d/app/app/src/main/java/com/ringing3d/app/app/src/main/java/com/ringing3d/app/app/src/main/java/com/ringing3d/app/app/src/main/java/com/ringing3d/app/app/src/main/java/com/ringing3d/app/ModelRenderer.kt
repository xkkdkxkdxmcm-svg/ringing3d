package com.ringing3d.app

import android.graphics.Bitmap
import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.opengl.GLUtils
import android.opengl.Matrix
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

private class GlSub(val count: Int, val ibo: Int, val tex: Int, val color: FloatArray)

private class GlMesh(
    val data: MeshData,
    val vao: Int,
    val vbo: Int,
    val subs: List<GlSub>,
    val buf: FloatArray,
    val fb: FloatBuffer
)

private class Snap(val scene: FbxScene?, val rt: Retargeter?, val seq: PoseSequence?, val modelVer: Int)

class ModelRenderer(private val listener: Listener) : GLSurfaceView.Renderer {

    interface Listener {
        fun onTime(t: Float, duration: Float)
        fun onGlError(msg: String)
    }

    @Volatile private var snap = Snap(null, null, null, 0)
    @Volatile var playing = false
    @Volatile var useRoot = true
    @Volatile var yaw = 0f
    @Volatile var pitch = 12f
    @Volatile var distMul = 1.9f
    @Volatile var speed = 1f
    @Volatile private var time = 0f
    @Volatile private var seekRequest = -1f

    private var meshProg = 0
    private var groundProg = 0
    private var uVP = 0
    private var uModel = 0
    private var uTex = 0
    private var uHasTex = 0
    private var uColor = 0
    private var uLight = 0
    private var gVP = 0
    private var gCenter = 0
    private var gHalf = 0
    private var gY = 0
    private var gCell = 0
    private var groundVao = 0
    private var groundVbo = 0
    private var glMeshes: List<GlMesh> = emptyList()
    private var builtVer = -1
    private var needRebuild = true
    private var aspect = 1f
    private var modelH = 1.8f
    private var centerY = 0.9f
    private var groundLevel = 0f
    private var poseOut: PoseOut? = null
    private var identitySkin = FloatArray(16)
    private var lastNs = 0L
    private var lastCb = 0L
    private val tmpP = FloatArray(99)
    private val tmpRoot = FloatArray(2)
    private val view = FloatArray(16)
    private val proj = FloatArray(16)
    private val vp = FloatArray(16)

    fun setModel(s: FbxScene?, r: Retargeter?) {
        val o = snap
        snap = Snap(s, r, o.seq, o.modelVer + 1)
    }

    fun setSequence(q: PoseSequence?) {
        val o = snap
        snap = Snap(o.scene, o.rt, q, o.modelVer)
        time = 0f
    }

    fun seekTo(t: Float) {
        seekRequest = t
    }

    fun hasModel(): Boolean = snap.scene != null

    fun orbit(dx: Float, dy: Float) {
        yaw -= dx * 0.4f
        pitch = (pitch + dy * 0.3f).coerceIn(-80f, 80f)
    }

    fun zoom(scale: Float) {
        distMul = (distMul / scale).coerceIn(0.5f, 8f)
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        try {
            meshProg = link(MESH_VS, MESH_FS)
            uVP = GLES30.glGetUniformLocation(meshProg, "uVP")
            uModel = GLES30.glGetUniformLocation(meshProg, "uModel")
            uTex = GLES30.glGetUniformLocation(meshProg, "uTex")
            uHasTex = GLES30.glGetUniformLocation(meshProg, "uHasTex")
            uColor = GLES30.glGetUniformLocation(meshProg, "uColor")
            uLight = GLES30.glGetUniformLocation(meshProg, "uLight")
            groundProg = link(GROUND_VS, GROUND_FS)
            gVP = GLES30.glGetUniformLocation(groundProg, "uVP")
            gCenter = GLES30.glGetUniformLocation(groundProg, "uCenter")
            gHalf = GLES30.glGetUniformLocation(groundProg, "uHalf")
            gY = GLES30.glGetUniformLocation(groundProg, "uY")
            gCell = GLES30.glGetUniformLocation(groundProg, "uCell")
        } catch (e: Exception) {
            listener.onGlError(e.message ?: "Shader hatası")
        }
        val quad = floatArrayOf(-1f, -1f, 1f, -1f, 1f, 1f, -1f, 1f)
        val ids = IntArray(1)
        GLES30.glGenVertexArrays(1, ids, 0)
        groundVao = ids[0]
        GLES30.glGenBuffers(1, ids, 0)
        groundVbo = ids[0]
        GLES30.glBindVertexArray(groundVao)
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, groundVbo)
        val qb = floatBuf(quad)
        GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, quad.size * 4, qb, GLES30.GL_STATIC_DRAW)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 8, 0)
        GLES30.glBindVertexArray(0)

        GLES30.glClearColor(0.05f, 0.06f, 0.08f, 1f)
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)
        GLES30.glDisable(GLES30.GL_CULL_FACE)
        glMeshes = emptyList()
        needRebuild = true
        lastNs = 0L
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        GLES30.glViewport(0, 0, width, height)
        aspect = width.toFloat() / max(height, 1).toFloat()
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT or GLES30.GL_DEPTH_BUFFER_BIT)
        val st = snap
        if (needRebuild || st.modelVer != builtVer) {
            try {
                rebuild(st, !needRebuild)
            } catch (e: Throwable) {
                listener.onGlError("Model GPU'ya yüklenemedi: ${e.message}")
                glMeshes = emptyList()
            }
            builtVer = st.modelVer
            needRebuild = false
        }

        val now = System.nanoTime()
        val dt = if (lastNs == 0L) 0f else (now - lastNs) / 1e9f
        lastNs = now

        val sq = st.seq
        val rt = st.rt
        val out = poseOut
        val sc = st.scene
        if (sq != null) {
            val req = seekRequest
            if (req >= 0f) {
                time = req.coerceIn(0f, sq.duration)
                seekRequest = -1f
            } else if (playing) {
                var t = time + dt * speed
                if (t > sq.duration) t = if (sq.duration > 0.01f) t % sq.duration else 0f
                time = t
            }
            if (now / 1_000_000L - lastCb > 100L) {
                lastCb = now / 1_000_000L
                listener.onTime(time, sq.duration)
            }
        }

        var skinArr = identitySkin
        var ox = 0f
        var oy = 0f
        var oz = 0f
        var rot = Quat.IDENTITY
        if (rt != null && out != null) {
            if (sq != null) {
                sq.sample(time, tmpP, tmpRoot)
                rt.pose(tmpP, tmpRoot[0], tmpRoot[1], useRoot, sq.torsoLen, out)
            } else {
                rt.bindPose(out)
            }
            skinArr = out.skin
            ox = out.ox; oy = out.oy; oz = out.oz
            rot = rt.dispRot
        }

        val d = modelH * distMul
        val yr = Math.toRadians(yaw.toDouble()).toFloat()
        val pr = Math.toRadians(pitch.toDouble()).toFloat()
        val tx = ox
        val ty = centerY + oy
        val tz = oz
        val ex = tx + d * sin(yr) * cos(pr)
        val ey = ty + d * sin(pr)
        val ez = tz + d * cos(yr) * cos(pr)
        Matrix.setLookAtM(view, 0, ex, ey, ez, tx, ty, tz, 0f, 1f, 0f)
        Matrix.perspectiveM(proj, 0, 45f, aspect, modelH * 0.05f, modelH * 80f)
        Matrix.multiplyMM(vp, 0, proj, 0, view, 0)

        if (groundProg != 0) {
            GLES30.glUseProgram(groundProg)
            GLES30.glUniformMatrix4fv(gVP, 1, false, vp, 0)
            GLES30.glUniform2f(gCenter, tx, tz)
            GLES30.glUniform1f(gHalf, modelH * 40f)
            GLES30.glUniform1f(gY, groundLevel)
            GLES30.glUniform1f(gCell, modelH / 6f)
            GLES30.glBindVertexArray(groundVao)
            GLES30.glDrawArrays(GLES30.GL_TRIANGLE_FAN, 0, 4)
            GLES30.glBindVertexArray(0)
        }

        if (sc != null && meshProg != 0 && glMeshes.isNotEmpty()) {
            val model = Mat4.multiply(Mat4.translation(ox, oy, oz), rot.toMatrix())
            GLES30.glUseProgram(meshProg)
            GLES30.glUniformMatrix4fv(uVP, 1, false, vp, 0)
            GLES30.glUniformMatrix4fv(uModel, 1, false, model, 0)
            GLES30.glUniform3f(uLight, 0.4f, 0.8f, 0.6f)
            GLES30.glUniform1i(uTex, 0)
            for (m in glMeshes) {
                skinMesh(m.data, skinArr, m.buf)
                m.fb.clear()
                m.fb.put(m.buf)
                m.fb.position(0)
                GLES30.glBindVertexArray(m.vao)
                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, m.vbo)
                GLES30.glBufferSubData(GLES30.GL_ARRAY_BUFFER, 0, m.buf.size * 4, m.fb)
                for (s in m.subs) {
                    if (s.tex != 0) {
                        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
                        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, s.tex)
                        GLES30.glUniform1i(uHasTex, 1)
                    } else {
                        GLES30.glUniform1i(uHasTex, 0)
                    }
                    GLES30.glUniform4f(uColor, s.color[0], s.color[1], s.color[2], s.color[3])
                    GLES30.glBindBuffer(GLES30.GL_ELEMENT_ARRAY_BUFFER, s.ibo)
                    GLES30.glDrawElements(GLES30.GL_TRIANGLES, s.count, GLES30.GL_UNSIGNED_INT, 0)
                }
                GLES30.glBindVertexArray(0)
            }
        }
    }

    private fun rebuild(st: Snap, releaseOld: Boolean) {
        if (releaseOld) releaseGl()
        glMeshes = emptyList()
        poseOut = null
        val sc = st.scene ?: run {
            modelH = 1.8f; centerY = 0.9f; groundLevel = 0f
            return
        }
        val rot = st.rt?.dispRot ?: Quat.IDENTITY
        val sk = sc.skeleton
        poseOut = PoseOut(max(1, sk.count))
        identitySkin = FloatArray(16 * max(1, sk.count))
        for (i in 0 until max(1, sk.count)) {
            identitySkin[i * 16] = 1f; identitySkin[i * 16 + 5] = 1f
            identitySkin[i * 16 + 10] = 1f; identitySkin[i * 16 + 15] = 1f
        }

        var minY = Float.MAX_VALUE
        var maxY = -Float.MAX_VALUE
        val list = ArrayList<GlMesh>()
        for (md in sc.meshes) {
            val vc = md.vertexCount
            val buf = FloatArray(vc * 8)
            for (v in 0 until vc) {
                buf[v * 8] = md.bindPos[v * 3]
                buf[v * 8 + 1] = md.bindPos[v * 3 + 1]
                buf[v * 8 + 2] = md.bindPos[v * 3 + 2]
                buf[v * 8 + 3] = md.bindNrm[v * 3]
                buf[v * 8 + 4] = md.bindNrm[v * 3 + 1]
                buf[v * 8 + 5] = md.bindNrm[v * 3 + 2]
                buf[v * 8 + 6] = md.uv[v * 2]
                buf[v * 8 + 7] = md.uv[v * 2 + 1]
                val y = rot.rotate(Vec3(md.bindPos[v * 3], md.bindPos[v * 3 + 1], md.bindPos[v * 3 + 2])).y
                if (y < minY) minY = y
                if (y > maxY) maxY = y
            }
            val fb = ByteBuffer.allocateDirect(buf.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
            fb.put(buf)
            fb.position(0)

            val ids = IntArray(1)
            GLES30.glGenVertexArrays(1, ids, 0)
            val vao = ids[0]
            GLES30.glGenBuffers(1, ids, 0)
            val vbo = ids[0]
            GLES30.glBindVertexArray(vao)
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, vbo)
            GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, buf.size * 4, fb, GLES30.GL_DYNAMIC_DRAW)
            GLES30.glEnableVertexAttribArray(0)
            GLES30.glVertexAttribPointer(0, 3, GLES30.GL_FLOAT, false, 32, 0)
            GLES30.glEnableVertexAttribArray(1)
            GLES30.glVertexAttribPointer(1, 3, GLES30.GL_FLOAT, false, 32, 12)
            GLES30.glEnableVertexAttribArray(2)
            GLES30.glVertexAttribPointer(2, 2, GLES30.GL_FLOAT, false, 32, 24)

            val subs = ArrayList<GlSub>()
            for (s in md.subMeshes) {
                GLES30.glGenBuffers(1, ids, 0)
                val ibo = ids[0]
                val ib = ByteBuffer.allocateDirect(s.indices.size * 4).order(ByteOrder.nativeOrder()).asIntBuffer()
                ib.put(s.indices)
                ib.position(0)
                GLES30.glBindBuffer(GLES30.GL_ELEMENT_ARRAY_BUFFER, ibo)
                GLES30.glBufferData(GLES30.GL_ELEMENT_ARRAY_BUFFER, s.indices.size * 4, ib, GLES30.GL_STATIC_DRAW)
                val tex = if (s.texture != null) uploadTexture(s.texture) else 0
                subs.add(GlSub(s.indices.size, ibo, tex, s.color))
            }
            GLES30.glBindVertexArray(0)
            list.add(GlMesh(md, vao, vbo, subs, buf, fb))
        }
        glMeshes = list
        if (minY < maxY) {
            modelH = maxY - minY
            centerY = minY + modelH * 0.5f
            groundLevel = st.rt?.groundY ?: minY
        }
    }

    private fun releaseGl() {
        val one = IntArray(1)
        for (m in glMeshes) {
            one[0] = m.vao
            GLES30.glDeleteVertexArrays(1, one, 0)
            one[0] = m.vbo
            GLES30.glDeleteBuffers(1, one, 0)
            for (s in m.subs) {
                one[0] = s.ibo
                GLES30.glDeleteBuffers(1, one, 0)
                if (s.tex != 0) {
                    one[0] = s.tex
                    GLES30.glDeleteTextures(1, one, 0)
                }
            }
        }
        glMeshes = emptyList()
    }

    private fun uploadTexture(bmp: Bitmap): Int {
        val id = IntArray(1)
        GLES30.glGenTextures(1, id, 0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, id[0])
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR_MIPMAP_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_REPEAT)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_REPEAT)
        GLUtils.texImage2D(GLES30.GL_TEXTURE_2D, 0, bmp, 0)
        GLES30.glGenerateMipmap(GLES30.GL_TEXTURE_2D)
        return id[0]
    }

    private fun skinMesh(m: MeshData, sk: FloatArray, buf: FloatArray) {
        val n = m.vertexCount
        val bp = m.bindPos
        val bn = m.bindNrm
        val ji = m.jointIdx
        val jw = m.jointW
        for (v in 0 until n) {
            val px = bp[v * 3]; val py = bp[v * 3 + 1]; val pz = bp[v * 3 + 2]
            val qx = bn[v * 3]; val qy = bn[v * 3 + 1]; val qz = bn[v * 3 + 2]
            var ox = 0f; var oy = 0f; var oz = 0f
            var nx = 0f; var ny = 0f; var nz = 0f
            var ws = 0f
            for (k in 0 until 4) {
                val j = ji[v * 4 + k]
                if (j < 0) continue
                val w = jw[v * 4 + k]
                if (w <= 0f) continue
                val o = j * 16
                ox += w * (sk[o] * px + sk[o + 4] * py + sk[o + 8] * pz + sk[o + 12])
                oy += w * (sk[o + 1] * px + sk[o + 5] * py + sk[o + 9] * pz + sk[o + 13])
                oz += w * (sk[o + 2] * px + sk[o + 6] * py + sk[o + 10] * pz + sk[o + 14])
                nx += w * (sk[o] * qx + sk[o + 4] * qy + sk[o + 8] * qz)
                ny += w * (sk[o + 1] * qx + sk[o + 5] * qy + sk[o + 9] * qz)
                nz += w * (sk[o + 2] * qx + sk[o + 6] * qy + sk[o + 10] * qz)
                ws += w
            }
            val b = v * 8
            if (ws <= 0f) {
                buf[b] = px; buf[b + 1] = py; buf[b + 2] = pz
                buf[b + 3] = qx; buf[b + 4] = qy; buf[b + 5] = qz
            } else {
                buf[b] = ox; buf[b + 1] = oy; buf[b + 2] = oz
                buf[b + 3] = nx; buf[b + 4] = ny; buf[b + 5] = nz
            }
        }
    }

    private fun floatBuf(a: FloatArray): FloatBuffer {
        val fb = ByteBuffer.allocateDirect(a.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        fb.put(a)
        fb.position(0)
        return fb
    }

    private fun compile(type: Int, src: String): Int {
        val s = GLES30.glCreateShader(type)
        GLES30.glShaderSource(s, src)
        GLES30.glCompileShader(s)
        val ok = IntArray(1)
        GLES30.glGetShaderiv(s, GLES30.GL_COMPILE_STATUS, ok, 0)
        if (ok[0] == 0) {
            val log = GLES30.glGetShaderInfoLog(s)
            GLES30.glDeleteShader(s)
            throw RuntimeException("Shader derlenemedi: $log")
        }
        return s
    }

    private fun link(vs: String, fs: String): Int {
        val v = compile(GLES30.GL_VERTEX_SHADER, vs)
        val f = compile(GLES30.GL_FRAGMENT_SHADER, fs)
        val p = GLES30.glCreateProgram()
        GLES30.glAttachShader(p, v)
        GLES30.glAttachShader(p, f)
        GLES30.glLinkProgram(p)
        val ok = IntArray(1)
        GLES30.glGetProgramiv(p, GLES30.GL_LINK_STATUS, ok, 0)
        if (ok[0] == 0) {
            val log = GLES30.glGetProgramInfoLog(p)
            GLES30.glDeleteProgram(p)
            throw RuntimeException("Shader bağlanamadı: $log")
        }
        GLES30.glDeleteShader(v)
        GLES30.glDeleteShader(f)
        return p
    }

    private companion object {
        const val MESH_VS = """#version 300 es
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNrm;
layout(location = 2) in vec2 aUv;
uniform mat4 uVP;
uniform mat4 uModel;
out vec3 vN;
out vec2 vUv;
void main() {
    vec4 w = uModel * vec4(aPos, 1.0);
    vN = mat3(uModel) * aNrm;
    vUv = aUv;
    gl_Position = uVP * w;
}
"""
        const val MESH_FS = """#version 300 es
precision mediump float;
in vec3 vN;
in vec2 vUv;
uniform sampler2D uTex;
uniform int uHasTex;
uniform vec4 uColor;
uniform vec3 uLight;
out vec4 oColor;
void main() {
    vec4 base = uColor;
    if (uHasTex == 1) {
        base = texture(uTex, vUv);
        if (base.a < 0.4) discard;
    }
    vec3 n = normalize(vN);
    if (!gl_FrontFacing) n = -n;
    float d = max(dot(n, normalize(uLight)), 0.0);
    float hemi = 0.5 + 0.5 * n.y;
    vec3 amb = mix(vec3(0.30, 0.29, 0.32), vec3(0.58, 0.60, 0.64), hemi);
    vec3 col = base.rgb * (amb + vec3(0.80, 0.77, 0.72) * d);
    oColor = vec4(col, 1.0);
}
"""
        const val GROUND_VS = """#version 300 es
precision highp float;
layout(location = 0) in vec2 aXZ;
uniform mat4 uVP;
uniform vec2 uCenter;
uniform float uHalf;
uniform float uY;
out vec3 vW;
void main() {
    vec3 p = vec3(uCenter.x + aXZ.x * uHalf, uY, uCenter.y + aXZ.y * uHalf);
    vW = p;
    gl_Position = uVP * vec4(p, 1.0);
}
"""
        const val GROUND_FS = """#version 300 es
precision highp float;
in vec3 vW;
uniform vec2 uCenter;
uniform float uHalf;
uniform float uCell;
out vec4 oColor;
void main() {
    vec2 p = vW.xz / uCell;
    vec2 g = abs(fract(p - 0.5) - 0.5) / max(fwidth(p), vec2(0.00001));
    float line = 1.0 - clamp(min(g.x, g.y), 0.0, 1.0);
    float fade = clamp(1.0 - length(vW.xz - uCenter) / uHalf, 0.0, 1.0);
    vec3 bg = vec3(0.09, 0.10, 0.12);
    vec3 col = mix(bg, vec3(0.38, 0.43, 0.52), line * 0.9);
    oColor = vec4(mix(vec3(0.05, 0.06, 0.08), col, fade), 1.0);
}
"""
    }
}
