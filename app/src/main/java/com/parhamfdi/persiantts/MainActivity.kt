package com.parhamfdi.persiantts

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.ui.Modifier
import com.parhamfdi.persiantts.ui.TtsScreen
import com.parhamfdi.persiantts.ui.theme.PersianTtsTheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            PersianTtsTheme {
                Surface(modifier = Modifier.fillMaxSize()) {
                    TtsScreen()
                }
            }
        }
    }
}
