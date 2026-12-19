package com.ringing3d.app

class RigException(msg: String) : Exception(msg)

class PoseOut(n: Int) {
    val world = FloatArray(16 * n)
    val skin = FloatArray(16 * n)
    var ox = 0f
    var oy = 0f
    var oz = 0f
}

internal fun frameQuat(lat: Vec3, up: Vec3): Quat? {
    val l = lat.normalized()
    if (l.length() < 0.5f) return null
    val ul = up.length()
    if (ul < 1e-6f) return null
    val u0 = up - l * up.dot(l)
    if (u0.length() < 0.05f * ul) return null
    val u = u0.normalized()
    val f = l.cross(u)
    return Quat.fromBasis(l, u, f)
}

class Retargeter(private val sk: Skeleton) {

    private companion object {
        const val SH = 0
        const val UA = 1
        const val FA = 2
        const val HA = 3
        const val UL = 4
        const val LL = 5
        const val FT = 6
        const val TO = 7
        val camel = Regex("(?<=[a-z0-9])(?=[A-Z])")
        val nonAlnum = Regex("[^A-Za-z0-9]+")
        val mixPrefix = Regex("(?i)^mixamorig\\d*_?")
        val bipRe = Regex("bip\\d*")
    }

    private val n = sk.count
    private val depth = IntArray(n)
    private var hips = -1
    private var neck = -1
    private var head = -1
    private val side = Array(2) { IntArray(8) { -1 } }
    private val spine = ArrayList<Int>()

    private val bindPos: Array<Vec3>
    private val bindDir = arrayOfNulls<Vec3>(n)
    private val qB: Quat
    private val qBinv: Quat
    private val ground = ArrayList<Int>()
    private val bindTorso: Float

    val dispRot: Quat
    val groundY: Float
    val summary: String

    init {
        for (i in 0 until n) depth[i] = if (sk.parent[i] < 0) 0 else depth[sk.parent[i]] + 1

        for (i in 0 until n) {
            val c = classify(sk.names[i])
            val sd = c.first
            val r = roleOf(sd, c.second)
            when {
                r == 100 -> if (hips < 0 || depth[i] < depth[hips]) hips = i
                r == 101 -> spine.add(i)
                r == 102 -> if (neck < 0 || depth[i] < depth[neck]) neck = i
                r == 103 -> if (head < 0 || depth[i] < depth[head]) head = i
                r in 0..7 && sd in 0..1 -> {
                    val cur = side[sd][r]
                    if (cur < 0 || depth[i] < depth[cur]) side[sd][r] = i
                }
            }
        }
        if (hips >= 0) {
            val h = hips
            spine.retainAll { isAncestor(h, it) && it != h }
        }
        spine.sortBy { depth[it] }

        val missing = ArrayList<String>()
        if (hips < 0) missing.add("Hips")
        if (neck < 0 && head < 0) missing.add("Neck/Head")
        val sn = arrayOf("Sol", "Sağ")
        for (s in 0..1) {
            if (side[s][UA] < 0) missing.add("${sn[s]} üst kol")
            if (side[s][FA] < 0) missing.add("${sn[s]} ön kol")
            if (side[s][UL] < 0) missing.add("${sn[s]} uyluk")
            if (side[s][LL] < 0) missing.add("${sn[s]} baldır")
        }
        if (missing.isNotEmpty()) {
            val sample = sk.names.take(40).joinToString(", ")
            throw RigException("İskelet tanınamadı. Eksik: ${missing.joinToString(", ")}\nModeldeki kemikler: $sample")
        }

        bindPos = Array(n) { Mat4.position(sk.bindWorld[it]) }

        val lat = bindPos[side[0][UL]] - bindPos[side[1][UL]]
        val top = if (neck >= 0) neck else head
        val upv = bindPos[top] - bindPos[hips]
        qB = frameQuat(lat, upv)
            ?: throw RigException("Karakterin duruşu (T-pose/A-pose) çözülemedi: sol-sağ bacak veya omurga yönü bulunamadı.")
        qBinv = qB.conjugate()
        dispRot = qBinv

        fun setDir(a: Int, b: Int) {
            if (a < 0 || b < 0) return
            val d = bindPos[b] - bindPos[a]
            if (d.length() > 1e-6f) bindDir[a] = d.normalized()
        }

        fun childAvg(a: Int) {
            if (a < 0) return
            var sum = Vec3.ZERO
            var cnt = 0
            for (i in 0 until n) {
                if (sk.parent[i] == a) {
                    sum = sum + bindPos[i]
                    cnt++
                }
            }
            if (cnt == 0) return
            val d = sum * (1f / cnt) - bindPos[a]
            if (d.length() > 1e-6f) bindDir[a] = d.normalized()
        }

        for (s in 0..1) {
            setDir(side[s][UA], side[s][FA])
            setDir(side[s][FA], side[s][HA])
            if (side[s][HA] >= 0) childAvg(side[s][HA])
            setDir(side[s][UL], side[s][LL])
            setDir(side[s][LL], side[s][FT])
            if (side[s][TO] >= 0) setDir(side[s][FT], side[s][TO]) else childAvg(side[s][FT])
            if (side[s][FT] >= 0) ground.add(side[s][FT])
            if (side[s][TO] >= 0) ground.add(side[s][TO])
        }

        val shBind = (bindPos[side[0][UA]] + bindPos[side[1][UA]]) * 0.5f
        val hpBind = (bindPos[side[0][UL]] + bindPos[side[1][UL]]) * 0.5f
        val bt = (shBind - hpBind).length()
        bindTorso = if (bt > 1e-6f) bt else 1f

        var gy = Float.MAX_VALUE
        for (b in ground) {
            val y = dispRot.rotate(bindPos[b]).y
            if (y < gy) gy = y
        }
        if (ground.isEmpty()) {
            gy = Float.MAX_VALUE
            for (i in 0 until n) {
                val y = dispRot.rotate(bindPos[i]).y
                if (y < gy) gy = y
            }
        }
        groundY = gy

        var matched = 1 + spine.size + (if (neck >= 0) 1 else 0) + (if (head >= 0) 1 else 0)
        for (s in 0..1) for (r in 0..7) if (side[s][r] >= 0) matched++
        summary = "Kemik eşleşmesi: $matched/${n} (omurga ${spine.size})"
    }

    private fun isAncestor(anc: Int, node: Int): Boolean {
        var c = sk.parent[node]
        while (c >= 0) {
            if (c == anc) return true
            c = sk.parent[c]
        }
        return false
    }

    private fun classify(raw: String): Pair<Int, String> {
        var s = raw.substringAfterLast(':').substringAfterLast('|')
        s = s.replace(mixPrefix, "")
        val toks = ArrayList<String>()
        for (p in s.split(nonAlnum)) {
            if (p.isEmpty()) continue
            for (q in p.split(camel)) if (q.isNotEmpty()) toks.add(q.lowercase())
        }
        var sd = -1
        val key = StringBuilder()
        for (t in toks) {
            if (t == "left" || t == "l") sd = 0
            else if (t == "right" || t == "r") sd = 1
            else if (t == "j" || t == "base" || t == "cc" || t == "def" || t == "org" || bipRe.matches(t)) {
                // önek/sonek gürültüsü
            } else key.append(t)
        }
        return Pair(sd, key.toString())
    }

    private fun roleOf(sd: Int, key: String): Int {
        if (sd < 0) {
            return when {
                key == "hips" || key == "hip" || key == "pelvis" -> 100
                key.startsWith("spine") || key == "chest" || key == "upperchest" -> 101
                key.startsWith("neck") -> 102
                key == "head" -> 103
                else -> -1
            }
        }
        return when (key) {
            "shoulder", "clavicle", "collar" -> SH
            "arm", "upperarm", "uparm" -> UA
            "forearm", "lowerarm", "lowarm" -> FA
            "hand" -> HA
            "upleg", "upperleg", "thigh" -> UL
            "leg", "lowerleg", "lowleg", "calf", "shin" -> LL
            "foot", "ankle" -> FT
            "toe", "toes", "ball" -> TO
            else -> -1
        }
    }

    fun bindPose(out: PoseOut) {
        for (i in 0 until n) {
            System.arraycopy(sk.bindWorld[i], 0, out.world, i * 16, 16)
            val id = Mat4.identity()
            System.arraycopy(id, 0, out.skin, i * 16, 16)
        }
        out.ox = 0f; out.oy = 0f; out.oz = 0f
    }

    fun pose(p: FloatArray, rootX: Float, rootZ: Float, useRoot: Boolean, torso: Float, out: PoseOut) {
        fun lm(i: Int) = Vec3(p[i * 3], p[i * 3 + 1], p[i * 3 + 2])
        fun ok(i: Int) = p[i * 3] != 0f || p[i * 3 + 1] != 0f || p[i * 3 + 2] != 0f
        fun dir(a: Int, b: Int): Vec3? {
            if (!ok(a) || !ok(b)) return null
            val d = lm(b) - lm(a)
            return if (d.length() < 1e-3f) null else d.normalized()
        }

        val delta = arrayOfNulls<Quat>(n)
        val shMid = (lm(11) + lm(12)) * 0.5f
        val hipMid = (lm(23) + lm(24)) * 0.5f
        val up = shMid - hipMid
        val eyeMid = (lm(2) + lm(5)) * 0.5f
        val mouthMid = (lm(9) + lm(10)) * 0.5f

        val qh = frameQuat(lm(23) - lm(24), up)
        val qs = frameQuat(lm(11) - lm(12), up)
        val qhd = frameQuat(lm(7) - lm(8), eyeMid - mouthMid)
        val dH0: Quat? = if (qh != null) qB * qh * qBinv else null
        val dS0: Quat? = if (qs != null) qB * qs * qBinv else null
        val dHd0: Quat? = if (qhd != null) qB * qhd * qBinv else null
        val dh: Quat = dH0 ?: dS0 ?: Quat.IDENTITY
        val ds: Quat = dS0 ?: dH0 ?: Quat.IDENTITY
        val dhead: Quat = dHd0 ?: ds

        delta[hips] = dh
        for (k in spine.indices) {
            delta[spine[k]] = Quat.slerp(dh, ds, (k + 1).toFloat() / spine.size)
        }
        if (neck >= 0) delta[neck] = Quat.slerp(ds, dhead, 0.5f)
        if (head >= 0) delta[head] = dhead

        fun swing(bone: Int, target: Vec3?) {
            if (bone < 0 || target == null) return
            val bd = bindDir[bone] ?: return
            delta[bone] = Quat.fromTo(bd, qB.rotate(target))
        }

        for (s in 0..1) {
            swing(side[s][UA], dir(11 + s, 13 + s))
            swing(side[s][FA], dir(13 + s, 15 + s))
            if (ok(15 + s) && ok(17 + s) && ok(19 + s)) {
                val hd = (lm(17 + s) + lm(19 + s)) * 0.5f - lm(15 + s)
                if (hd.length() > 1e-3f) swing(side[s][HA], hd.normalized())
            }
            swing(side[s][UL], dir(23 + s, 25 + s))
            swing(side[s][LL], dir(25 + s, 27 + s))
            swing(side[s][FT], dir(27 + s, 31 + s))
        }

        // Katı (rigid) iskelet: sadece dönme + konum. Ölçek/çarpıklık hiç kullanılmaz,
        // bu yüzden kemikler uzayamaz.
        // rel[i]  = kemiğin bind duruşuna göre dünya dönmesi
        // pos[i]  = kemiğin yeni dünya konumu
        // skin[i] = T(pos) * R(rel) * T(-bindPos)
        val rel = Array(n) { Quat.IDENTITY }
        val pos = Array(n) { Vec3.ZERO }
        for (i in 0 until n) {
            val par = sk.parent[i]
            val d = delta[i]
            rel[i] = d ?: (if (par < 0) Quat.IDENTITY else rel[par])
            pos[i] = if (par < 0) bindPos[i] else pos[par] + rel[par].rotate(bindPos[i] - bindPos[par])

            val wm = rel[i].toMatrix()
            wm[12] = pos[i].x; wm[13] = pos[i].y; wm[14] = pos[i].z
            System.arraycopy(wm, 0, out.world, i * 16, 16)

            val sm = rel[i].toMatrix()
            val rb = rel[i].rotate(bindPos[i])
            sm[12] = pos[i].x - rb.x
            sm[13] = pos[i].y - rb.y
            sm[14] = pos[i].z - rb.z
            System.arraycopy(sm, 0, out.skin, i * 16, 16)
        }

        val u = if (torso > 1e-3f) bindTorso / torso else 1f
        out.ox = if (useRoot) rootX * u else 0f
        out.oz = if (useRoot) rootZ * u else 0f
        var oy = 0f
        if (ground.isNotEmpty()) {
            var minY = Float.MAX_VALUE
            for (b in ground) {
                val y = dispRot.rotate(Mat4.position(out.world, b * 16)).y
                if (y < minY) minY = y
            }
            oy = groundY - minY
        }
        out.oy = oy
    }
}
