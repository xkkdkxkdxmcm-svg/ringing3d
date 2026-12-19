package com.ringing3d.app

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.Inflater

class FbxException(msg: String) : Exception(msg)

class FbxNode(val name: String, val props: List<Any>, val children: List<FbxNode>) {
    fun child(n: String): FbxNode? {
        for (c in children) if (c.name == n) return c
        return null
    }

    fun childrenNamed(n: String): List<FbxNode> = children.filter { it.name == n }

    fun str(i: Int): String = (props.getOrNull(i) as? String) ?: ""

    fun num(i: Int): Double = when (val v = props.getOrNull(i)) {
        is Double -> v
        is Int -> v.toDouble()
        is Long -> v.toDouble()
        else -> 0.0
    }

    fun long(i: Int): Long = when (val v = props.getOrNull(i)) {
        is Long -> v
        is Int -> v.toLong()
        is Double -> v.toLong()
        else -> 0L
    }

    fun doubles(): DoubleArray? = props.firstOrNull() as? DoubleArray
    fun ints(): IntArray? = props.firstOrNull() as? IntArray
    fun bytes(): ByteArray? = props.firstOrNull() as? ByteArray
}

object FbxParser {

    fun parse(data: ByteArray): List<FbxNode> {
        val magic = "Kaydara FBX Binary"
        if (data.size < 40 || String(data, 0, 18, Charsets.US_ASCII) != magic) {
            throw FbxException("Bu dosya Binary FBX değil. ASCII FBX desteklenmiyor; Mixamo'da 'FBX Binary (.fbx)' seç.")
        }
        val bb = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)
        val version = bb.getInt(23)
        val wide = version >= 7500
        val headerSize = if (wide) 24 else 12
        val nodes = ArrayList<FbxNode>()
        var pos = 27
        while (pos + headerSize + 1 <= data.size) {
            val r = readNode(bb, data, pos, wide) ?: break
            nodes.add(r.first)
            pos = r.second
        }
        return nodes
    }

    private fun readNode(bb: ByteBuffer, data: ByteArray, start: Int, wide: Boolean): Pair<FbxNode, Int>? {
        var p = start
        val endOffset: Long
        val numProps: Long
        val propLen: Long
        if (wide) {
            endOffset = bb.getLong(p)
            numProps = bb.getLong(p + 8)
            propLen = bb.getLong(p + 16)
            p += 24
        } else {
            endOffset = bb.getInt(p).toLong() and 0xFFFFFFFFL
            numProps = bb.getInt(p + 4).toLong() and 0xFFFFFFFFL
            propLen = bb.getInt(p + 8).toLong() and 0xFFFFFFFFL
            p += 12
        }
        val nameLen = data[p].toInt() and 0xFF
        p += 1
        if (endOffset == 0L) return null
        if (endOffset > data.size.toLong()) throw FbxException("FBX dosyası bozuk veya yarım.")
        val name = String(data, p, nameLen, Charsets.US_ASCII)
        p += nameLen

        val props = ArrayList<Any>()
        var pp = p
        for (i in 0 until numProps.toInt()) {
            pp = readProp(bb, data, pp, props)
        }
        val end = endOffset.toInt()
        var cp = p + propLen.toInt()
        val children = ArrayList<FbxNode>()
        while (cp < end) {
            val r = readNode(bb, data, cp, wide) ?: break
            children.add(r.first)
            cp = r.second
        }
        return Pair(FbxNode(name, props, children), end)
    }

    private fun readProp(bb: ByteBuffer, data: ByteArray, p0: Int, out: ArrayList<Any>): Int {
        var p = p0
        val t = (data[p].toInt() and 0xFF).toChar()
        p += 1
        when (t) {
            'Y' -> { out.add(bb.getShort(p).toInt()); p += 2 }
            'C' -> { out.add(data[p].toInt()); p += 1 }
            'I' -> { out.add(bb.getInt(p)); p += 4 }
            'F' -> { out.add(bb.getFloat(p).toDouble()); p += 4 }
            'D' -> { out.add(bb.getDouble(p)); p += 8 }
            'L' -> { out.add(bb.getLong(p)); p += 8 }
            'f', 'd', 'l', 'i', 'b' -> {
                val len = bb.getInt(p)
                val enc = bb.getInt(p + 4)
                val clen = bb.getInt(p + 8)
                p += 12
                val esz = when (t) { 'f' -> 4; 'd' -> 8; 'l' -> 8; 'i' -> 4; else -> 1 }
                val rawLen = len * esz
                val src: ByteBuffer
                val base: Int
                if (enc == 0) {
                    src = bb
                    base = p
                    p += rawLen
                } else {
                    val inflated = inflate(data, p, clen, rawLen)
                    src = ByteBuffer.wrap(inflated).order(ByteOrder.LITTLE_ENDIAN)
                    base = 0
                    p += clen
                }
                val arr: Any = when (t) {
                    'f' -> DoubleArray(len) { src.getFloat(base + it * 4).toDouble() }
                    'd' -> DoubleArray(len) { src.getDouble(base + it * 8) }
                    'l' -> LongArray(len) { src.getLong(base + it * 8) }
                    'i' -> IntArray(len) { src.getInt(base + it * 4) }
                    else -> ByteArray(len) { src.get(base + it) }
                }
                out.add(arr)
            }
            'S' -> {
                val len = bb.getInt(p)
                p += 4
                out.add(String(data, p, len, Charsets.UTF_8))
                p += len
            }
            'R' -> {
                val len = bb.getInt(p)
                p += 4
                out.add(data.copyOfRange(p, p + len))
                p += len
            }
            else -> throw FbxException("FBX içinde bilinmeyen veri tipi: $t")
        }
        return p
    }

    private fun inflate(data: ByteArray, off: Int, clen: Int, outLen: Int): ByteArray {
        val inf = Inflater()
        inf.setInput(data, off, clen)
        val out = ByteArray(outLen)
        var n = 0
        try {
            while (n < outLen) {
                val r = inf.inflate(out, n, outLen - n)
                if (r == 0 && (inf.finished() || inf.needsInput() || inf.needsDictionary())) break
                n += r
            }
        } finally {
            inf.end()
        }
        if (n != outLen) throw FbxException("FBX sıkıştırılmış veri okunamadı.")
        return out
    }
}
