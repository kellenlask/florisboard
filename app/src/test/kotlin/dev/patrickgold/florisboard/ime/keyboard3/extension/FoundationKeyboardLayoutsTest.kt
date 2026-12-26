package dev.patrickgold.florisboard.ime.keyboard3.extension

import dev.patrickgold.florisboard.ime.keyboard3.touch.TouchModelOptions
import dev.patrickgold.florisboard.ime.keyboard3.touch.computeTouchModel
import io.kotest.core.spec.style.FunSpec
import io.kotest.matchers.collections.shouldNotBeEmpty
import io.kotest.matchers.nulls.shouldNotBeNull
import io.kotest.matchers.shouldBe
import io.kotest.matchers.types.shouldBeInstanceOf
import kotlinx.coroutines.coroutineScope
import org.k3lp.lib.meta.source.SourceFileRef
import org.k3lp.lib.text.WillRequireMigrationToRichErrors
import org.k3lp.model.K3CompileResult
import org.k3lp.model.K3ImpliedImports
import org.k3lp.model.K3ImportResolver
import org.k3lp.model.compileToModel
import org.k3lp.model.layer.K3LayerId
import java.io.File

@OptIn(WillRequireMigrationToRichErrors::class)
class FoundationKeyboardLayoutsTest : FunSpec({
    val foundationDir = File("src/main/assets/extensions/org.florisboard.k3.foundation")

    fun loadFile(relPath: String): org.k3lp.lib.meta.source.TextSourceFile {
        val file = File(foundationDir, relPath)
        val xml = file.readText()
        return org.k3lp.lib.meta.source.TextSourceFile(
            object : SourceFileRef {
                override fun toString(): String = relPath
            },
            xml,
        )
    }

    val importResolver = K3ImportResolver { path, _ ->
        val clean = path.substringAfter("flex://org.florisboard.k3.foundation/", path).removePrefix("/")
        loadFile("import/$clean")
    }
    val impliedImports = K3ImpliedImports(
        displays = listOf("flex://org.florisboard.k3.foundation/displays-implied.xml"),
        keys = listOf("flex://org.florisboard.k3.foundation/keys-implied.xml"),
    )

    for (layoutId in AVAILABLE_FOUNDATION_LAYOUTS.keys) {
        test("layout '$layoutId' compiles cleanly with symbol-2 and math layers") {
            val result = loadFile("keyboard/$layoutId.xml").compileToModel(importResolver, impliedImports)
            val success = result.shouldBeInstanceOf<K3CompileResult.Success>()

            val touchModel = coroutineScope {
                computeTouchModel(success.model, TouchModelOptions.Default)
            }
            val keyboard = touchModel.selectKeyboard(deviceWidthMm = 65)

            for (expectedLayer in listOf("base", "shift", "symbol-1", "symbol-2", "math", "numeric")) {
                val layer = keyboard.layers[K3LayerId(expectedLayer)]
                layer.shouldNotBeNull()
                layer.keys.shouldNotBeEmpty()
            }

            keyboard.layers[K3LayerId("symbol-2")]!!.keys.none { it.attrs.gap } shouldBe true
            keyboard.layers[K3LayerId("math")]!!.keys.none { it.attrs.gap } shouldBe true
        }
    }
})
