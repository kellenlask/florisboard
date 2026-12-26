package org.florisboard.libnative

object KBoardLlmNative {
    @Volatile
    private var loaded: Boolean = false

    private fun ensureLoaded(): Boolean {
        if (loaded) return true
        return try {
            System.loadLibrary("kboard_llm")
            loaded = true
            true
        } catch (_: UnsatisfiedLinkError) {
            false
        }
    }

    fun isAvailable(): Boolean = ensureLoaded() && nativeIsAvailable()

    fun loadModel(path: String, nCtx: Int = 384, nThreads: Int = 4): Long {
        if (!ensureLoaded()) return 0L
        return nativeLoadModel(path, nCtx, nThreads)
    }

    fun unloadModel(handle: Long) {
        if (!loaded || handle == 0L) return
        nativeUnloadModel(handle)
    }

    fun evalContext(handle: Long, prompt: String): Float {
        if (!loaded || handle == 0L) return -1f
        return nativeEvalContext(handle, prompt)
    }

    fun getTopNextWords(handle: Long, maxCount: Int): Array<String> {
        if (!loaded || handle == 0L) return emptyArray()
        return nativeGetTopNextWords(handle, maxCount)
    }

    fun scoreWords(handle: Long, words: Array<String>): FloatArray {
        if (!loaded || handle == 0L || words.isEmpty()) return FloatArray(words.size) { Float.NaN }
        return nativeScoreWords(handle, words)
    }

    /** Returns `[totalTokens, reusedTokens, evaluatedTokens]` from the most recent `evalContext` call. */
    fun getLastEvalStats(handle: Long): IntArray {
        if (!loaded || handle == 0L) return intArrayOf(0, 0, 0)
        return nativeGetLastEvalStats(handle)
    }

    @JvmStatic
    private external fun nativeIsAvailable(): Boolean

    @JvmStatic
    private external fun nativeLoadModel(path: String, nCtx: Int, nThreads: Int): Long

    @JvmStatic
    private external fun nativeUnloadModel(handle: Long)

    @JvmStatic
    private external fun nativeEvalContext(handle: Long, prompt: String): Float

    @JvmStatic
    private external fun nativeGetTopNextWords(handle: Long, maxCount: Int): Array<String>

    @JvmStatic
    private external fun nativeScoreWords(handle: Long, words: Array<String>): FloatArray

    @JvmStatic
    private external fun nativeGetLastEvalStats(handle: Long): IntArray
}
