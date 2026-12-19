package com.wsr.danencoder

import java.io.File

const val DATA_DIR = "src/main/resources"

data class GoEmotionsData(
    val text: String,
    val label: Int,
)

sealed interface GoEmotionsDatasets {
    val dir: String
    val numClasses: Int

    fun train(): List<GoEmotionsData> = read("train")

    fun dev(): List<GoEmotionsData> = read("dev")

    fun test(): List<GoEmotionsData> = read("test")

    private fun read(split: String): List<GoEmotionsData> {
        val path = "$DATA_DIR/$dir/corpus-$split.tsv"
        return File(path).readLines().filter { it.isNotBlank() }.map { line ->
            val (label, _, text) = line.split("\t", limit = 3)
            GoEmotionsData(text = text, label = label.toInt())
        }
    }

    data object Sentiment : GoEmotionsDatasets {
        override val dir = "goemo-sen4"
        override val numClasses = 4
    }

    data object Ekman : GoEmotionsDatasets {
        override val dir = "goemo-ek7"
        override val numClasses = 7
    }
}
