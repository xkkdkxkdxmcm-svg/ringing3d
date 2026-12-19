package com.ringing3d.app

import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

class Vec3(@JvmField val x: Float, @JvmField val y: Float, @JvmField val z: Float) {
    operator fun plus(o: Vec3) = Vec3(x + o.x, y + o.y, z + o.z)
    operator fun minus(o: Vec3) = Vec3(x - o.x, y - o.y, z - o.z)
    operator fun times(s: Float) = Vec3(x * s, y * s, z * s)
    fun dot(o: Vec3): Float = x * o.x + y * o.y + z * o.z
    fun cross(o: Vec3) = Vec3(y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x)
    fun length(): Float = sqrt(x * x + y * y + z * z)
    fun normalized(): Vec3 {
        val l = length()
        return if (l < 1e-8f) ZERO else Vec3(x / l, y / l, z / l)
    }

    companion object {
        val ZERO = Vec3(0f, 0f, 0f)
    }
}

class Quat(@JvmField val x: Float, @JvmField val y: Float, @JvmField val z: Float, @JvmField val w: Float) {
    operator fun times(o: Quat) = Quat(
        w * o.x + x * o.w + y * o.z - z * o.y,
        w * o.y - x * o.z + y * o.w + z * o.x,
        w * o.z + x * o.y - y * o.x + z * o.w,
        w * o.w - x * o.x - y * o.y - z * o.z
    )

    fun conjugate() = Quat(-x, -y, -z, w)

    fun normalized(): Quat {
        val l = sqrt(x * x + y * y + z * z + w * w)
        return if (l < 1e-8f) IDENTITY else Quat(x / l, y / l, z / l, w / l)
    }

    fun rotate(v: Vec3): Vec3 {
        val tx = 2f * (y * v.z - z * v.y)
        val ty = 2f * (z * v.x - x * v.z)
        val tz = 2f * (x * v.y - y * v.x)
        return Vec3(
            v.x + w * tx + (y * tz - z * ty),
            v.y + w * ty + (z * tx - x * tz),
            v.z + w * tz + (x * ty - y * tx)
        )
    }

    fun dot(o: Quat): Float = x * o.x + y * o.y + z * o.z + w * o.w

    /** 4x4 sütun-ana (column-major) dönüş matrisi üretir. */
    fun toMatrix(): FloatArray {
        val m = Mat4.identity()
        val xx = x * x; val yy = y * y; val zz = z * z
        val xy = x * y; val xz = x * z; val yz = y * z
        val wx = w * x; val wy = w * y; val wz = w * z
        m[0] = 1f - 2f * (yy + zz); m[1] = 2f * (xy + wz); m[2] = 2f * (xz - wy)
        m[4] = 2f * (xy - wz); m[5] = 1f - 2f * (xx + zz); m[6] = 2f * (yz + wx)
        m[8] = 2f * (xz + wy); m[9] = 2f * (yz - wx); m[10] = 1f - 2f * (xx + yy)
        return m
    }

    companion object {
        val IDENTITY = Quat(0f, 0f, 0f, 1f)

        fun fromTo(a: Vec3, b: Vec3): Quat {
            val d = a.dot(b)
            if (d > 0.999999f) return IDENTITY
            if (d < -0.999999f) {
                var axis = a.cross(Vec3(1f, 0f, 0f))
                if (axis.length() < 1e-4f) axis = a.cross(Vec3(0f, 1f, 0f))
                axis = axis.normalized()
                return Quat(axis.x, axis.y, axis.z, 0f)
            }
            val c = a.cross(b)
            return Quat(c.x, c.y, c.z, 1f + d).normalized()
        }

        fun slerp(a: Quat, b0: Quat, t: Float): Quat {
            var b = b0
            var d = a.dot(b)
            if (d < 0f) {
                b = Quat(-b.x, -b.y, -b.z, -b.w)
                d = -d
            }
            if (d > 0.9995f) {
                return Quat(
                    a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t,
                    a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t
                ).normalized()
            }
            val theta0 = acos(d.coerceIn(-1f, 1f))
            val theta = theta0 * t
            val s0 = cos(theta) - d * sin(theta) / sin(theta0)
            val s1 = sin(theta) / sin(theta0)
            return Quat(
                a.x * s0 + b.x * s1, a.y * s0 + b.y * s1,
                a.z * s0 + b.z * s1, a.w * s0 + b.w * s1
            ).normalized()
        }

        fun fromBasis(bx: Vec3, by: Vec3, bz: Vec3): Quat {
            val m00 = bx.x; val m10 = bx.y; val m20 = bx.z
            val m01 = by.x; val m11 = by.y; val m21 = by.z
            val m02 = bz.x; val m12 = bz.y; val m22 = bz.z
            val tr = m00 + m11 + m22
            val qx: Float; val qy: Float; val qz: Float; val qw: Float
            if (tr > 0f) {
                val s = sqrt(tr + 1f) * 2f
                qw = 0.25f * s
                qx = (m21 - m12) / s
                qy = (m02 - m20) / s
                qz = (m10 - m01) / s
            } else if (m00 > m11 && m00 > m22) {
                val s = sqrt(1f + m00 - m11 - m22) * 2f
                qw = (m21 - m12) / s
                qx = 0.25f * s
                qy = (m01 + m10) / s
                qz = (m02 + m20) / s
            } else if (m11 > m22) {
                val s = sqrt(1f + m11 - m00 - m22) * 2f
                qw = (m02 - m20) / s
                qx = (m01 + m10) / s
                qy = 0.25f * s
                qz = (m12 + m21) / s
            } else {
                val s = sqrt(1f + m22 - m00 - m11) * 2f
                qw = (m10 - m01) / s
                qx = (m02 + m20) / s
                qy = (m12 + m21) / s
                qz = 0.25f * s
            }
            return Quat(qx, qy, qz, qw).normalized()
        }

        fun axisAngle(ax: Int, rad: Float): Quat {
            val s = sin(rad * 0.5f)
            val c = cos(rad * 0.5f)
            return when (ax) {
                0 -> Quat(s, 0f, 0f, c)
                1 -> Quat(0f, s, 0f, c)
                else -> Quat(0f, 0f, s, c)
            }
        }
    }
}

/** 4x4 matrisler: FloatArray(16), sütun-ana düzen (OpenGL / FBX ile aynı). */
object Mat4 {
    fun identity(): FloatArray {
        val m = FloatArray(16)
        m[0] = 1f; m[5] = 1f; m[10] = 1f; m[15] = 1f
        return m
    }

    fun mul(out: FloatArray, oOff: Int, a: FloatArray, aOff: Int, b: FloatArray, bOff: Int) {
        val t = FloatArray(16)
        for (c in 0 until 4) {
            for (r in 0 until 4) {
                var s = 0f
                for (k in 0 until 4) s += a[aOff + k * 4 + r] * b[bOff + c * 4 + k]
                t[c * 4 + r] = s
            }
        }
        System.arraycopy(t, 0, out, oOff, 16)
    }

    fun multiply(a: FloatArray, b: FloatArray): FloatArray {
        val o = FloatArray(16)
        mul(o, 0, a, 0, b, 0)
        return o
    }

    fun translation(x: Float, y: Float, z: Float): FloatArray {
        val m = identity()
        m[12] = x; m[13] = y; m[14] = z
        return m
    }

    fun scale(x: Float, y: Float, z: Float): FloatArray {
        val m = identity()
        m[0] = x; m[5] = y; m[10] = z
        return m
    }

    fun euler(rxDeg: Double, ryDeg: Double, rzDeg: Double, order: Int): FloatArray {
        val rad = Math.PI / 180.0
        val q = floatArrayOf((rxDeg * rad).toFloat(), (ryDeg * rad).toFloat(), (rzDeg * rad).toFloat())
        val seq = when (order) {
            1 -> intArrayOf(0, 2, 1)
            2 -> intArrayOf(1, 2, 0)
            3 -> intArrayOf(1, 0, 2)
            4 -> intArrayOf(2, 0, 1)
            5 -> intArrayOf(2, 1, 0)
            else -> intArrayOf(0, 1, 2)
        }
        var r = Quat.IDENTITY
        for (ax in seq) {
            r = Quat.axisAngle(ax, q[ax]) * r
        }
        return r.normalized().toMatrix()
    }

    fun invert(m: FloatArray): FloatArray? {
        val n = 4
        val a = Array(n) { DoubleArray(2 * n) }
        for (r in 0 until n) {
            for (c in 0 until n) a[r][c] = m[c * 4 + r].toDouble()
            a[r][n + r] = 1.0
        }
        for (col in 0 until n) {
            var piv = col
            var best = abs(a[col][col])
            for (r in col + 1 until n) {
                if (abs(a[r][col]) > best) {
                    best = abs(a[r][col]); piv = r
                }
            }
            if (best < 1e-14) return null
            if (piv != col) {
                val tmp = a[piv]; a[piv] = a[col]; a[col] = tmp
            }
            val d = a[col][col]
            for (c in 0 until 2 * n) a[col][c] /= d
            for (r in 0 until n) {
                if (r != col) {
                    val f = a[r][col]
                    if (f != 0.0) for (c in 0 until 2 * n) a[r][c] -= f * a[col][c]
                }
            }
        }
        val out = FloatArray(16)
        for (r in 0 until n) for (c in 0 until n) out[c * 4 + r] = a[r][n + c].toFloat()
        return out
    }

    fun fromTRS(t: Vec3, r: Quat, s: Vec3): FloatArray {
        val m = r.toMatrix()
        for (i in 0 until 3) m[i] *= s.x
        for (i in 4 until 7) m[i] *= s.y
        for (i in 8 until 11) m[i] *= s.z
        m[12] = t.x; m[13] = t.y; m[14] = t.z
        return m
    }

    fun position(m: FloatArray, off: Int = 0): Vec3 = Vec3(m[off + 12], m[off + 13], m[off + 14])

    fun rotationOf(m: FloatArray, off: Int = 0): Quat {
        val c0 = Vec3(m[off], m[off + 1], m[off + 2]).normalized()
        val c1 = Vec3(m[off + 4], m[off + 5], m[off + 6]).normalized()
        val c2 = Vec3(m[off + 8], m[off + 9], m[off + 10]).normalized()
        return Quat.fromBasis(c0, c1, c2)
    }

    class Trs(val t: Vec3, val r: Quat, val s: Vec3)

    fun decompose(m: FloatArray): Trs {
        val c0 = Vec3(m[0], m[1], m[2])
        val c1 = Vec3(m[4], m[5], m[6])
        val c2 = Vec3(m[8], m[9], m[10])
        var sx = c0.length(); val sy = c1.length(); val sz = c2.length()
        if (sx < 1e-8f) sx = 1e-8f
        val det = c0.cross(c1).dot(c2)
        if (det < 0f) sx = -sx
        val n0 = c0 * (1f / sx)
        val n1 = c1 * (1f / (if (sy < 1e-8f) 1e-8f else sy))
        val n2 = c2 * (1f / (if (sz < 1e-8f) 1e-8f else sz))
        return Trs(Vec3(m[12], m[13], m[14]), Quat.fromBasis(n0, n1, n2), Vec3(sx, sy, sz))
    }

    fun transformPoint(m: FloatArray, p: Vec3): Vec3 = Vec3(
        m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
        m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
        m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]
    )
}
