package com.parhamfdi.persiantts.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

private val Teal = Color(0xFF0F766E)
private val Sand = Color(0xFFF3EDE4)
private val Ink = Color(0xFF1C1917)

private val Scheme = lightColorScheme(
    primary = Teal,
    onPrimary = Color.White,
    background = Sand,
    onBackground = Ink,
    surface = Color(0xFFFAF7F2),
    onSurface = Ink,
)

@Composable
fun PersianTtsTheme(content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = Scheme, content = content)
}
