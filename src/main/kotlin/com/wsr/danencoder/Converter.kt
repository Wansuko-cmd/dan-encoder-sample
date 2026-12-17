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

/** 入力の最大の長さ(語数)。これを超えた分は切る */
const val MAX_LENGTH = 64

/** 語彙に入れる語の、train での最小の出現回数 */
private const val VOCAB_MIN_COUNT = 2

/** 語彙。出現が [VOCAB_MIN_COUNT] 回以上の語を辞書順に並べる(実行のたびに同じ並びにするため)。train の文から作る。特殊トークンは含まない([WordsD1] が足す) */
fun List<GoEmotionsData>.toVocab(): List<String> =
    flatMap { splitWords(it.text) }
        .groupingBy { it }
        .eachCount()
        .filterValues { it >= VOCAB_MIN_COUNT }
        .keys
        .sorted()

private val SPACES = Regex("\\s+")

/** 英語の分かち書き。小文字にして空白で区切るだけで、記号は語に付いたまま */
fun splitWords(text: String): List<String> = text.lowercase().split(SPACES).filter { it.isNotBlank() }

/**
 * 文を単語ID列(D1(i)、末尾は padding)にする入力専用の Converter。
 * IDの割り当てはここだけで決める。0番が padding([PAD_INDEX])、1番が未知語([UNK_INDEX])、`words` の語は2番から。
 */
@Serializable
class WordsD1(
    override val i: Int,
    private val words: List<String>,
) : Converter.D1<List<String>>() {
    /** 埋め込みの語彙数(特殊トークン + `words`) */
    val vocabSize: Int get() = words.size + SPECIAL_TOKEN_COUNT

    private val wordToId = words.withIndex().associate { (index, word) -> word to (index + SPECIAL_TOKEN_COUNT).toFloat() }

    override fun encode(input: List<String>): Batch<IOType.D1> =
        input
            .map { sentence ->
                // 語が1つも無い文は平均の分母が0になるので、未知語1つとして扱う
                val ids = splitWords(sentence).take(i).map { wordToId[it] ?: UNK_INDEX.toFloat() }.ifEmpty { listOf(UNK_INDEX.toFloat()) }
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

/**
 * クラス番号を扱う出力側の Converter。encode は番号を one-hot にし、decode は softmax の出力を、最も大きいクラスの番号にする。
 * 確率そのものは返さない(AUC など、確率を使う指標は取れない)。
 */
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
