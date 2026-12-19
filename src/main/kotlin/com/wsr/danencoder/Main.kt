package com.wsr.danencoder

import com.wsr.knist.Backend
import com.wsr.knist.base.KotlinBackend
import com.wsr.knist.batch.reduction.average.batchAverage
import com.wsr.knist.batch.shape.toBatch
import com.wsr.knist.core.unwrap
import com.wsr.knist.cpu.loadCPUBackend
import com.wsr.knist.network.optimizer.Scheduler
import com.wsr.knist.network.optimizer.adam.AdamW
import kotlinx.coroutines.runBlocking
import kotlin.random.Random

private val DATASET = GoEmotionsDatasets.Sentiment

enum class Model {
    Dan,
    Encoder,
    ;

    companion object {
        val target = Dan
    }
}

private const val SEED = 0
private val RANDOM = Random(seed = SEED)

private const val EPOCHS = 10
private const val BATCH_SIZE = 32
private const val LEARNING_RATE = 0.001f

fun main() = runBlocking {
    Backend.set(loadCPUBackend(fallback = KotlinBackend))

    println("データ読み込み")
    val train = DATASET.train()
    val dev = DATASET.dev()
    val test = DATASET.test()
    val vocab = train.toVocab()
    println("train=${train.size} dev=${dev.size} test=${test.size} vocab=${vocab.size}")

    val optimizer =
        AdamW(
            scheduler =
                Scheduler.CosineAnnealing(
                    minRate = LEARNING_RATE / 10,
                    maxRate = LEARNING_RATE,
                    stepSize = (train.size / BATCH_SIZE) * EPOCHS,
                    warmUp = 200,
                    initialRate = 0f,
                ),
        )

    val network = when (Model.target) {
        Model.Dan -> createDan(vocab, DATASET.numClasses, optimizer, SEED + 1)
        Model.Encoder -> createEncoder(vocab, DATASET.numClasses, optimizer, SEED + 1)
    }

    println("訓練開始: task=$DATASET model=${Model.target}")
    repeat(EPOCHS) { epoch ->
        val losses = train
            .shuffled(RANDOM)
            .chunked(BATCH_SIZE)
            .map { data ->
                val input = data.map { it.text }
                val label = data.map { it.label }
                network.train(input, label)
            }
            .toBatch()
        val loss = losses.batchAverage().unwrap()
        val devF1 = network.macroF1(dev, DATASET.numClasses)
        val testF1 = network.macroF1(test, DATASET.numClasses)
        println("ep=${epoch + 1}/$EPOCHS loss=$loss dev-f1=$devF1 test-f1=$testF1")
    }
    println("訓練完了")
}

suspend fun Classifier.macroF1(
    data: List<GoEmotionsData>,
    numClasses: Int,
): Float {
    val predicted = data.map { it.text }.chunked(256).flatMap { expect(it) }
    val actual = data.map { it.label }
    return (0 until numClasses).map { f1(predicted, actual, it) }.average().toFloat()
}

private fun f1(
    predicted: List<Int>,
    actual: List<Int>,
    c: Int,
): Float {
    val tp = predicted.indices.count { predicted[it] == c && actual[it] == c }.toFloat()
    val precision = tp / maxOf(1, predicted.count { it == c })
    val recall = tp / maxOf(1, actual.count { it == c })
    return if (precision + recall == 0f) 0f else 2 * precision * recall / (precision + recall)
}
