package com.ringing3d.app

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import kotlin.math.roundToInt
import kotlin.math.sqrt

class Skeleton(
    val names: Array<String>,
    val parent: IntArray,
    val bindWorld: Array<FloatArray>,
    val invBind: Array<FloatArray>,
    val bindT: Array<Vec3>,
    val bindR: Array<Quat>,
    val bindS: Array<Vec3>
) {
    val count: Int get() = names.size
}

class SubMesh(val indices: IntArray, val texture: Bitmap?, val color: FloatArray)

class MeshData(
    val name: String,
    val bindPos: FloatArray,
    val bindNrm: FloatArray,
    val uv: FloatArray,
    val jointIdx: IntArray,
    val jointW: FloatArray,
    val subMeshes: List<SubMesh>
) {
    val vertexCount: Int get() = bindPos.size / 3
}

class FbxScene(val skeleton: Skeleton, val meshes: List<MeshData>, val info: String)

object FbxLoad {
    fun load(data: ByteArray, extraTex: Map<String, ByteArray>): FbxScene =
        FbxLoader(FbxParser.parse(data), extraTex).run()
}

private class Obj(val id: Long, val cls: String, val sub: String, val name: String, val node: FbxNode)

private class Conn(val child: Long, val parent: Long, val prop: String)

private class Layer(val mapping: String, val ref: String, val data: DoubleArray, val index: IntArray?)

private data class WeldKey(val cp: Int, val n: Int, val uv: Long)

private class IntBuf {
    var a = IntArray(1024)
    var n = 0
    fun add(v: Int) {
        if (n == a.size) a = a.copyOf(n * 2)
        a[n++] = v
    }

    fun toArray(): IntArray = a.copyOf(n)
}

private class FbxLoader(private val top: List<FbxNode>, private val extraTex: Map<String, ByteArray>) {

    private val objs = LinkedHashMap<Long, Obj>()
    private val kidsOf = HashMap<Long, ArrayList<Conn>>()
    private val parentsOf = HashMap<Long, ArrayList<Conn>>()
    private val localCache = HashMap<Long, FloatArray>()
    private val globalCache = HashMap<Long, FloatArray>()
    private val texCache = HashMap<Long, Bitmap?>()

    fun run(): FbxScene {
        val objectsNode = top.firstOrNull { it.name == "Objects" }
            ?: throw FbxException("FBX içinde 'Objects' bölümü bulunamadı.")
        for (n in objectsNode.children) {
            if (n.props.isEmpty()) continue
            val id = n.long(0)
            val name = n.str(1).substringBefore("\u0000\u0001")
            objs[id] = Obj(id, n.name, n.str(2), name, n)
        }
        val connNode = top.firstOrNull { it.name == "Connections" }
        if (connNode != null) {
            for (c in connNode.children) {
                if (c.name != "C") continue
                val conn = Conn(c.long(1), c.long(2), c.str(3))
                kidsOf.getOrPut(conn.parent) { ArrayList() }.add(conn)
                parentsOf.getOrPut(conn.child) { ArrayList() }.add(conn)
            }
        }

        val models = objs.values.filter { it.cls == "Model" }

        val boneLink = HashMap<Long, FloatArray>()
        val boneIds = HashSet<Long>()
        for (o in objs.values) {
            if (o.cls != "Deformer" || o.sub != "Cluster") continue
            val bone = kids(o.id, "Model").firstOrNull() ?: continue
            boneIds.add(bone.id)
            if (!boneLink.containsKey(bone.id)) {
                val tl = o.node.child("TransformLink")?.doubles()
                if (tl != null && tl.size >= 16) boneLink[bone.id] = toFloat16(tl)
            }
        }

        val skelSubs = setOf("LimbNode", "Root", "Null", "Limb", "Skeleton")
        val skelSet = HashSet<Long>()
        for (m in models) if (m.id in boneIds || m.sub in skelSubs) skelSet.add(m.id)
        val childrenMap = HashMap<Long, ArrayList<Long>>()
        val roots = ArrayList<Long>()
        for (m in models) {
            if (m.id !in skelSet) continue
            val p = modelParent(m.id)
            if (p != null && p in skelSet) childrenMap.getOrPut(p) { ArrayList() }.add(m.id) else roots.add(m.id)
        }
        val order = ArrayList<Long>()
        val parentIdx = ArrayList<Int>()
        fun visit(id: Long, pIdx: Int) {
            val my = order.size
            order.add(id)
            parentIdx.add(pIdx)
            childrenMap[id]?.forEach { visit(it, my) }
        }
        for (r in roots) visit(r, -1)

        val n = order.size
        val idxOf = HashMap<Long, Int>()
        for (i in 0 until n) idxOf[order[i]] = i

        val names = Array(n) { objs[order[it]]?.name ?: "bone$it" }
        val parent = IntArray(n) { parentIdx[it] }
        val bindWorld = Array(n) { boneLink[order[it]] ?: globalOf(order[it]) }
        val invBind = Array(n) { Mat4.invert(bindWorld[it]) ?: Mat4.identity() }
        val bindT = Array(n) { Vec3.ZERO }
        val bindR = Array(n) { Quat.IDENTITY }
        val bindS = Array(n) { Vec3(1f, 1f, 1f) }
        for (i in 0 until n) {
            val local = if (parent[i] < 0) bindWorld[i] else Mat4.multiply(invBind[parent[i]], bindWorld[i])
            val trs = Mat4.decompose(local)
            bindT[i] = trs.t
            bindR[i] = trs.r
            bindS[i] = trs.s
        }
        val skeleton = Skeleton(names, parent, bindWorld, invBind, bindT, bindR, bindS)

        val meshes = ArrayList<MeshData>()
        for (m in models) {
            if (m.sub != "Mesh") continue
            val geom = kids(m.id, "Geometry").firstOrNull() ?: continue
            val md = buildMesh(m, geom, idxOf)
            if (md != null) meshes.add(md)
        }
        if (meshes.isEmpty()) throw FbxException("FBX içinde mesh (3D yüzey) bulunamadı.")

        var textured = 0
        for (md in meshes) for (s in md.subMeshes) if (s.texture != null) textured++
        val info = "${n} kemik, ${meshes.size} mesh, ${textured} dokulu parça"
        return FbxScene(skeleton, meshes, info)
    }

    private fun kids(id: Long, cls: String): List<Obj> {
        val list = kidsOf[id] ?: return emptyList()
        val out = ArrayList<Obj>()
        for (c in list) {
            val o = objs[c.child]
            if (o != null && o.cls == cls) out.add(o)
        }
        return out
    }

    private fun modelParent(id: Long): Long? {
        val list = parentsOf[id] ?: return null
        for (c in list) {
            val o = objs[c.parent]
            if (o != null && o.cls == "Model") return c.parent
        }
        return null
    }

    private fun toFloat16(d: DoubleArray): FloatArray = FloatArray(16) { d[it].toFloat() }

    private fun props70(node: FbxNode): HashMap<String, DoubleArray> {
        val map = HashMap<String, DoubleArray>()
        val p70 = node.child("Properties70") ?: return map
        for (p in p70.children) {
            if (p.name != "P") continue
            val vals = ArrayList<Double>()
            for (i in 4 until p.props.size) {
                val v = p.props[i]
                if (v is Double) vals.add(v)
                else if (v is Int) vals.add(v.toDouble())
                else if (v is Long) vals.add(v.toDouble())
            }
            map[p.str(0)] = vals.toDoubleArray()
        }
        return map
    }

    private fun computeLocal(node: FbxNode): FloatArray {
        val p = props70(node)
        fun v3(k: String, d: Double): DoubleArray {
            val a = p[k]
            return if (a != null && a.size >= 3) a else doubleArrayOf(d, d, d)
        }
        fun tr(a: DoubleArray) = Mat4.translation(a[0].toFloat(), a[1].toFloat(), a[2].toFloat())
        fun trInv(a: DoubleArray) = Mat4.translation(-a[0].toFloat(), -a[1].toFloat(), -a[2].toFloat())

        val t = v3("Lcl Translation", 0.0)
        val r = v3("Lcl Rotation", 0.0)
        val s = v3("Lcl Scaling", 1.0)
        val pre = v3("PreRotation", 0.0)
        val post = v3("PostRotation", 0.0)
        val roff = v3("RotationOffset", 0.0)
        val rp = v3("RotationPivot", 0.0)
        val soff = v3("ScalingOffset", 0.0)
        val sp = v3("ScalingPivot", 0.0)
        val order = (p["RotationOrder"]?.getOrNull(0) ?: 0.0).toInt()

        var m = tr(t)
        m = Mat4.multiply(m, tr(roff))
        m = Mat4.multiply(m, tr(rp))
        m = Mat4.multiply(m, Mat4.euler(pre[0], pre[1], pre[2], 0))
        m = Mat4.multiply(m, Mat4.euler(r[0], r[1], r[2], order))
        val postInv = Mat4.invert(Mat4.euler(post[0], post[1], post[2], 0)) ?: Mat4.identity()
        m = Mat4.multiply(m, postInv)
        m = Mat4.multiply(m, trInv(rp))
        m = Mat4.multiply(m, tr(soff))
        m = Mat4.multiply(m, tr(sp))
        m = Mat4.multiply(m, Mat4.scale(s[0].toFloat(), s[1].toFloat(), s[2].toFloat()))
        m = Mat4.multiply(m, trInv(sp))
        return m
    }

    private fun localOf(id: Long): FloatArray {
        val c = localCache[id]
        if (c != null) return c
        val o = objs[id]
        val m = if (o == null) Mat4.identity() else computeLocal(o.node)
        localCache[id] = m
        return m
    }

    private fun globalOf(id: Long): FloatArray {
        val c = globalCache[id]
        if (c != null) return c
        val loc = localOf(id)
        val p = modelParent(id)
        val g = if (p == null || p == id) loc else Mat4.multiply(globalOf(p), loc)
        globalCache[id] = g
        return g
    }

    private fun layer(g: FbxNode, elem: String, dataName: String, idxName: String): Layer? {
        val e = g.child(elem) ?: return null
        val d = e.child(dataName)?.doubles() ?: return null
        return Layer(
            e.child("MappingInformationType")?.str(0) ?: "",
            e.child("ReferenceInformationType")?.str(0) ?: "",
            d,
            e.child(idxName)?.ints()
        )
    }

    private fun attrIndex(l: Layer, pv: Int, cp: Int, poly: Int): Int {
        val direct = when (l.mapping) {
            "ByPolygonVertex" -> pv
            "ByVertice", "ByVertex", "ByControlPoint" -> cp
            "ByPolygon" -> poly
            else -> 0
        }
        val ia = l.index
        return if (ia != null && l.ref == "IndexToDirect" && direct < ia.size) ia[direct] else direct
    }

    private fun addInfluence(j: IntArray, w: FloatArray, cp: Int, bone: Int, wt: Float, ncp: Int) {
        if (cp < 0 || cp >= ncp || wt <= 0f) return
        val o = cp * 4
        var minK = 0
        var minW = Float.MAX_VALUE
        for (k in 0 until 4) {
            if (j[o + k] < 0) {
                j[o + k] = bone
                w[o + k] = wt
                return
            }
            if (w[o + k] < minW) {
                minW = w[o + k]
                minK = k
            }
        }
        if (wt > minW) {
            j[o + minK] = bone
            w[o + minK] = wt
        }
    }

    private fun q10(x: Float): Int = (x.coerceIn(-1f, 1f) * 511f).roundToInt() + 512

    private fun buildMesh(model: Obj, geom: Obj, idxOf: Map<Long, Int>): MeshData? {
        val g = geom.node
        val verts = g.child("Vertices")?.doubles() ?: return null
        val pvi = g.child("PolygonVertexIndex")?.ints() ?: return null
        if (verts.size < 9 || pvi.size < 3) return null
        val ncp = verts.size / 3

        val cpJoint = IntArray(ncp * 4) { -1 }
        val cpW = FloatArray(ncp * 4)
        var meshBind: FloatArray? = null
        var skinned = false
        for (skin in kids(geom.id, "Deformer")) {
            if (skin.sub != "Skin") continue
            for (cl in kids(skin.id, "Deformer")) {
                if (cl.sub != "Cluster") continue
                val boneId = kids(cl.id, "Model").firstOrNull()?.id ?: continue
                val bi = idxOf[boneId] ?: continue
                val ind = cl.node.child("Indexes")?.ints() ?: continue
                val wts = cl.node.child("Weights")?.doubles() ?: continue
                if (meshBind == null) {
                    val tm = cl.node.child("Transform")?.doubles()
                    if (tm != null && tm.size >= 16) meshBind = toFloat16(tm)
                }
                val cnt = minOf(ind.size, wts.size)
                for (k in 0 until cnt) addInfluence(cpJoint, cpW, ind[k], bi, wts[k].toFloat(), ncp)
                skinned = true
            }
        }
        val bindM: FloatArray = (if (skinned) meshBind else null) ?: globalOf(model.id)
        val pm = modelParent(model.id)
        val rigidBone: Int = if (!skinned && pm != null) (idxOf[pm] ?: -1) else -1

        val nl = layer(g, "LayerElementNormal", "Normals", "NormalsIndex")
        val ul = layer(g, "LayerElementUV", "UV", "UVIndex")
        val ml = g.child("LayerElementMaterial")
        val matMapping = ml?.child("MappingInformationType")?.str(0) ?: ""
        val matArr = ml?.child("Materials")?.ints()

        val pvCount = pvi.size
        val oPos = FloatArray(pvCount * 3)
        val oNrm = FloatArray(pvCount * 3)
        val oUv = FloatArray(pvCount * 2)
        val oCp = IntArray(pvCount)
        var vc = 0
        val weld = HashMap<WeldKey, Int>()
        val subs = HashMap<Int, IntBuf>()
        var vid = IntArray(16)

        var i = 0
        var poly = 0
        while (i < pvCount) {
            var e = i
            while (e < pvCount && pvi[e] >= 0) e++
            val last = if (e < pvCount) e else pvCount - 1
            val cnt = last - i + 1
            if (cnt >= 3) {
                if (vid.size < cnt) vid = IntArray(cnt * 2)
                for (k in 0 until cnt) {
                    val pv = i + k
                    val raw = pvi[pv]
                    val cp = if (raw < 0) raw.inv() else raw
                    if (cp < 0 || cp >= ncp) {
                        vid[k] = 0
                        continue
                    }
                    var nx = 0f; var ny = 0f; var nz = 0f
                    var nKey = 0
                    if (nl != null) {
                        val ni = attrIndex(nl, pv, cp, poly)
                        if (ni >= 0 && ni * 3 + 2 < nl.data.size) {
                            nx = nl.data[ni * 3].toFloat()
                            ny = nl.data[ni * 3 + 1].toFloat()
                            nz = nl.data[ni * 3 + 2].toFloat()
                            nKey = q10(nx) or (q10(ny) shl 10) or (q10(nz) shl 20)
                        }
                    }
                    var u = 0f; var v = 0f
                    var uvKey = 0L
                    if (ul != null) {
                        val ui = attrIndex(ul, pv, cp, poly)
                        if (ui >= 0 && ui * 2 + 1 < ul.data.size) {
                            u = ul.data[ui * 2].toFloat()
                            v = ul.data[ui * 2 + 1].toFloat()
                            uvKey = (u.toBits().toLong() shl 32) or (v.toBits().toLong() and 0xFFFFFFFFL)
                        }
                    }
                    val key = WeldKey(cp, nKey, uvKey)
                    var id = weld[key]
                    if (id == null) {
                        id = vc++
                        weld[key] = id
                        val px = verts[cp * 3].toFloat()
                        val py = verts[cp * 3 + 1].toFloat()
                        val pz = verts[cp * 3 + 2].toFloat()
                        oPos[id * 3] = bindM[0] * px + bindM[4] * py + bindM[8] * pz + bindM[12]
                        oPos[id * 3 + 1] = bindM[1] * px + bindM[5] * py + bindM[9] * pz + bindM[13]
                        oPos[id * 3 + 2] = bindM[2] * px + bindM[6] * py + bindM[10] * pz + bindM[14]
                        val tx = bindM[0] * nx + bindM[4] * ny + bindM[8] * nz
                        val ty = bindM[1] * nx + bindM[5] * ny + bindM[9] * nz
                        val tz = bindM[2] * nx + bindM[6] * ny + bindM[10] * nz
                        val tl = sqrt(tx * tx + ty * ty + tz * tz)
                        if (tl > 1e-8f) {
                            oNrm[id * 3] = tx / tl; oNrm[id * 3 + 1] = ty / tl; oNrm[id * 3 + 2] = tz / tl
                        }
                        oUv[id * 2] = u
                        oUv[id * 2 + 1] = 1f - v
                        oCp[id] = cp
                    }
                    vid[k] = id
                }
                var mat = 0
                if (matArr != null) {
                    mat = when (matMapping) {
                        "ByPolygon" -> if (poly < matArr.size) matArr[poly] else 0
                        else -> if (matArr.isNotEmpty()) matArr[0] else 0
                    }
                    if (mat < 0) mat = 0
                }
                val buf = subs.getOrPut(mat) { IntBuf() }
                for (k in 1 until cnt - 1) {
                    buf.add(vid[0]); buf.add(vid[k]); buf.add(vid[k + 1])
                }
            }
            poly++
            i = last + 1
        }
        if (vc == 0 || subs.isEmpty()) return null

        val pos = oPos.copyOf(vc * 3)
        val nrm = oNrm.copyOf(vc * 3)
        val uv = oUv.copyOf(vc * 2)
        val subIdx = HashMap<Int, IntArray>()
        for ((k, b) in subs) subIdx[k] = b.toArray()

        if (nl == null) computeNormals(pos, nrm, subIdx.values)

        val jIdx = IntArray(vc * 4) { -1 }
        val jW = FloatArray(vc * 4)
        for (v in 0 until vc) {
            if (rigidBone >= 0) {
                jIdx[v * 4] = rigidBone
                jW[v * 4] = 1f
                continue
            }
            val cp = oCp[v]
            var sum = 0f
            for (k in 0 until 4) if (cpJoint[cp * 4 + k] >= 0) sum += cpW[cp * 4 + k]
            if (sum > 0f) {
                for (k in 0 until 4) {
                    val j = cpJoint[cp * 4 + k]
                    if (j >= 0) {
                        jIdx[v * 4 + k] = j
                        jW[v * 4 + k] = cpW[cp * 4 + k] / sum
                    }
                }
            }
        }

        val mats = kids(model.id, "Material")
        val subList = ArrayList<SubMesh>()
        for (k in subIdx.keys.sorted()) {
            val mo = if (mats.isEmpty()) null else mats[minOf(k, mats.size - 1)]
            var bmp: Bitmap? = null
            var color = floatArrayOf(0.8f, 0.8f, 0.8f, 1f)
            if (mo != null) {
                val dc = props70(mo.node)["DiffuseColor"]
                if (dc != null && dc.size >= 3) color = floatArrayOf(dc[0].toFloat(), dc[1].toFloat(), dc[2].toFloat(), 1f)
                bmp = diffuseTexture(mo)
            }
            subList.add(SubMesh(subIdx[k]!!, bmp, color))
        }
        return MeshData(model.name, pos, nrm, uv, jIdx, jW, subList)
    }

    private fun computeNormals(pos: FloatArray, nrm: FloatArray, lists: Collection<IntArray>) {
        java.util.Arrays.fill(nrm, 0f)
        for (idx in lists) {
            var t = 0
            while (t + 2 < idx.size) {
                val a = idx[t]; val b = idx[t + 1]; val c = idx[t + 2]
                val ux = pos[b * 3] - pos[a * 3]; val uy = pos[b * 3 + 1] - pos[a * 3 + 1]; val uz = pos[b * 3 + 2] - pos[a * 3 + 2]
                val vx = pos[c * 3] - pos[a * 3]; val vy = pos[c * 3 + 1] - pos[a * 3 + 1]; val vz = pos[c * 3 + 2] - pos[a * 3 + 2]
                val nx = uy * vz - uz * vy
                val ny = uz * vx - ux * vz
                val nz = ux * vy - uy * vx
                for (q in intArrayOf(a, b, c)) {
                    nrm[q * 3] += nx; nrm[q * 3 + 1] += ny; nrm[q * 3 + 2] += nz
                }
                t += 3
            }
        }
        for (v in 0 until nrm.size / 3) {
            val l = sqrt(nrm[v * 3] * nrm[v * 3] + nrm[v * 3 + 1] * nrm[v * 3 + 1] + nrm[v * 3 + 2] * nrm[v * 3 + 2])
            if (l > 1e-12f) {
                nrm[v * 3] /= l; nrm[v * 3 + 1] /= l; nrm[v * 3 + 2] /= l
            } else {
                nrm[v * 3 + 1] = 1f
            }
        }
    }

    private fun isDiffuseProp(p: String): Boolean {
        val l = p.lowercase()
        return l.isEmpty() || l == "diffusecolor" || l.contains("basecolor") || l.contains("base_color") ||
            l.contains("color_map") || l == "color"
    }

    private fun diffuseTexture(mat: Obj): Bitmap? {
        val list = kidsOf[mat.id] ?: return null
        for (c in list) {
            val o = objs[c.child] ?: continue
            if (o.cls != "Texture") continue
            if (!isDiffuseProp(c.prop)) continue
            val b = textureBitmap(o)
            if (b != null) return b
        }
        return null
    }

    private fun baseName(s: String): String = s.replace('\\', '/').substringAfterLast('/').lowercase()

    private fun textureBitmap(tex: Obj): Bitmap? {
        if (texCache.containsKey(tex.id)) return texCache[tex.id]
        var bytes: ByteArray? = null
        val video = kids(tex.id, "Video").firstOrNull()
        val content = video?.node?.child("Content")?.bytes()
        if (content != null && content.size > 16) bytes = content
        if (bytes == null) {
            val names = ArrayList<String>()
            tex.node.child("RelativeFilename")?.let { names.add(it.str(0)) }
            tex.node.child("FileName")?.let { names.add(it.str(0)) }
            video?.node?.child("RelativeFilename")?.let { names.add(it.str(0)) }
            video?.node?.child("Filename")?.let { names.add(it.str(0)) }
            for (nm in names) {
                if (nm.isEmpty()) continue
                val found = extraTex[baseName(nm)]
                if (found != null) {
                    bytes = found
                    break
                }
            }
        }
        val b = if (bytes != null) decode(bytes) else null
        texCache[tex.id] = b
        return b
    }

    private fun decode(b: ByteArray): Bitmap? {
        return try {
            val o = BitmapFactory.Options()
            o.inJustDecodeBounds = true
            BitmapFactory.decodeByteArray(b, 0, b.size, o)
            var s = 1
            while (o.outWidth / s > 2048 || o.outHeight / s > 2048) s *= 2
            val o2 = BitmapFactory.Options()
            o2.inSampleSize = s
            o2.inPreferredConfig = Bitmap.Config.ARGB_8888
            BitmapFactory.decodeByteArray(b, 0, b.size, o2)
        } catch (e: Throwable) {
            null
        }
    }
}
