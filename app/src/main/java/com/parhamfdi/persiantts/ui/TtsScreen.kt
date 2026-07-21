package com.parhamfdi.persiantts.ui

import android.app.Application
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import androidx.lifecycle.viewmodel.compose.viewModel
import com.parhamfdi.persiantts.tts.ChatterboxEngine
import com.parhamfdi.persiantts.tts.ModelDownloader
import com.parhamfdi.persiantts.tts.ModelStore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

data class TtsUiState(
    val text: String = "سلام! به آزمایش تبدیل متن به گفتار خوش آمدید.",
    val status: String = "آماده",
    val busy: Boolean = false,
    val modelsReady: Boolean = false,
    val downloadFraction: Float? = null,
    val error: String? = null,
)

class TtsViewModel(app: Application) : AndroidViewModel(app) {
    private val store = ModelStore(app)
    private val modelBaseUrl: String =
        app.getSharedPreferences("tts", 0)
            .getString("model_base_url", DEFAULT_MODEL_BASE_URL)!!

    private val _state = MutableStateFlow(TtsUiState(modelsReady = store.isReady()))
    val state: StateFlow<TtsUiState> = _state

    fun onTextChange(value: String) {
        _state.update { it.copy(text = value, error = null) }
    }

    fun prepareModels() {
        if (_state.value.busy) return
        viewModelScope.launch {
            _state.update { it.copy(busy = true, status = "در حال دریافت مدل…", error = null) }
            try {
                withContext(Dispatchers.IO) {
                    ModelDownloader(store, modelBaseUrl).download { p ->
                        val frac = if (p.total > 0) p.done.toFloat() / p.total else null
                        _state.update {
                            it.copy(
                                status = "دانلود ${p.file}",
                                downloadFraction = frac,
                            )
                        }
                    }
                }
                _state.update {
                    it.copy(
                        busy = false,
                        modelsReady = true,
                        status = "مدل آماده است",
                        downloadFraction = null,
                    )
                }
            } catch (t: Throwable) {
                _state.update {
                    it.copy(
                        busy = false,
                        status = "خطا در دانلود",
                        error = t.message ?: t.toString(),
                        downloadFraction = null,
                    )
                }
            }
        }
    }

    fun speak() {
        if (_state.value.busy) return
        if (!store.isReady()) {
            prepareModels()
            return
        }
        val text = _state.value.text.trim()
        if (text.isEmpty()) {
            _state.update { it.copy(error = "متن خالی است") }
            return
        }
        viewModelScope.launch {
            _state.update { it.copy(busy = true, status = "در حال تبدیل…", error = null) }
            try {
                withContext(Dispatchers.Default) {
                    ChatterboxEngine(store).use { engine ->
                        val wav = engine.synthesize(text)
                        engine.play(wav)
                    }
                }
                _state.update { it.copy(busy = false, status = "پخش شد") }
            } catch (t: Throwable) {
                _state.update {
                    it.copy(
                        busy = false,
                        status = "خطا",
                        error = t.message ?: t.toString(),
                    )
                }
            }
        }
    }

    companion object {
        const val DEFAULT_MODEL_BASE_URL =
            "https://github.com/parhamfdi/PersianTTS/releases/download/models-v1"
    }
}

@Composable
fun TtsScreen(vm: TtsViewModel = viewModel()) {
    val state by vm.state.collectAsState()
    CompositionLocalProvider(LocalLayoutDirection provides LayoutDirection.Rtl) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(20.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            Text(
                text = "تبدیل متن به گفتار فارسی",
                style = MaterialTheme.typography.headlineSmall,
                textAlign = TextAlign.Center,
            )
            Text(
                text = "Chatterbox Persian — کاملاً روی گوشی (پس از دانلود مدل)",
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurface.copy(alpha = 0.7f),
                textAlign = TextAlign.Center,
            )

            OutlinedTextField(
                value = state.text,
                onValueChange = vm::onTextChange,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(180.dp),
                label = { Text("متن فارسی") },
            )

            if (!state.modelsReady) {
                Button(
                    onClick = vm::prepareModels,
                    enabled = !state.busy,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text("دانلود مدل (یک‌بار)")
                }
            }

            Button(
                onClick = vm::speak,
                enabled = !state.busy,
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text(if (state.modelsReady) "تبدیل به صدا" else "دانلود مدل و پخش")
            }

            Text(text = state.status)
            val fraction = state.downloadFraction
            if (fraction != null) {
                LinearProgressIndicator(
                    progress = fraction.coerceIn(0f, 1f),
                    modifier = Modifier.fillMaxWidth(),
                )
            }
            if (state.busy && state.downloadFraction == null) {
                CircularProgressIndicator()
            }
            val err = state.error
            if (err != null) {
                Text(text = err, color = MaterialTheme.colorScheme.error)
            }
            Spacer(modifier = Modifier.height(24.dp))
        }
    }
}
