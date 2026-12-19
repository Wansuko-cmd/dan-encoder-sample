package com.wsr.danencoder

import com.wsr.knist.base.data.DataBuffer
import com.wsr.knist.batch.Batch
import com.wsr.knist.batch.reduction.maxIndex
import com.wsr.knist.batch.shape.toBatch
import com.wsr.knist.batch.unwrap
import com.wsr.knist.core.IOType
import com.wsr.knist.core.d1
import com.wsr.knist.network.converter.Converter
import kotlinx.serialization.Serializable

const val MAX_LENGTH = 64
private const val VOCAB_MIN_COUNT = 2

private val SPACES = Regex("\\s+")

// 語彙リスト
fun List<GoEmotionsData>.toVocab(): List<String> =
    flatMap { splitWords(it.text) }
        .groupingBy { it }
        .eachCount()
        .filterValues { it >= VOCAB_MIN_COUNT }
        .keys
        .sorted()

// 文章 -> 単語ごとに区切る
fun splitWords(text: String): List<String> = text.lowercase()
    .split(SPACES)
    .filter { it.isNotBlank() }

// 文章 -> 単語列ID
@Serializable
class WordsD1(
    override val i: Int,
    private val words: List<String>,
) : Converter.D1<List<String>>() {
    val vocabSize: Int get() = words.size + SPECIAL_TOKEN_COUNT

    private val wordToId = words.withIndex()
        .associate { (index, word) -> word to (index + SPECIAL_TOKEN_COUNT).toFloat() }

    override fun encode(input: List<String>): Batch<IOType.D1> =
        input
            .map { sentence ->
                val ids = splitWords(sentence).take(i)
                    .map { wordToId[it] ?: UNK_INDEX.toFloat() }
                    .ifEmpty { listOf(UNK_INDEX.toFloat()) }

                FloatArray(i) { PAD_INDEX.toFloat() }
                    .apply { ids.toFloatArray().copyInto(this) }
                    .let { IOType.d1(it) }
            }.toBatch()

    override fun decode(input: Batch<IOType.D1>): List<String> = error("入力専用")

    companion object {
        const val PAD_INDEX = 0
        const val UNK_INDEX = 1
        private const val SPECIAL_TOKEN_COUNT = 2
    }
}

// one-hot ベクトル <-> 所属するクラス
@Serializable
class ClassConverter(
    override val i: Int,
) : Converter.D1<List<Int>>() {
    override fun encode(input: List<Int>): Batch<IOType.D1> {
        val value = FloatArray(input.size * i)
        input.forEachIndexed { b, label -> value[b * i + label] = 1f }
        return Batch(size = input.size, shape = listOf(i), value = DataBuffer.create(value))
    }

    override fun decode(input: Batch<IOType.D1>): List<Int> =
        input
            .maxIndex()
            .unwrap()
            .map { it.toInt() }
}
