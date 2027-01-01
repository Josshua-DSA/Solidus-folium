//! Locked Obsidian Emerald theme tokens and two-tier framing widgets for Folium Terminal TUI.
//! Supports truecolor RGB default and NO_COLOR graceful fallback.
//! All readable body/metadata text meets WCAG AA (>= 4.5:1 on dark surfaces).

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Padding};

#[derive(Debug, Clone, Copy)]
pub struct ObsidianTheme {
    pub no_color: bool,
    pub bg: Color,
    pub panel: Color,
    pub raised: Color,
    pub row_alt: Color,
    pub border: Color,
    pub border_strong: Color,
    pub text_primary: Color,
    pub text_secondary: Color,
    pub text_dim: Color,
    pub text_muted: Color,
    pub accent: Color,
    pub accent_hover: Color,
    pub on_accent: Color,
    pub negative: Color,
    pub on_negative: Color,
    pub warning: Color,
    pub on_warning: Color,
}

impl ObsidianTheme {
    pub fn from_env() -> Self {
        let no_color = std::env::var_os("NO_COLOR").is_some();
        Self::new(no_color)
    }

    pub fn new(no_color: bool) -> Self {
        if no_color {
            return Self {
                no_color: true,
                bg: Color::Reset,
                panel: Color::Reset,
                raised: Color::Reset,
                row_alt: Color::Reset,
                border: Color::Reset,
                border_strong: Color::Reset,
                text_primary: Color::Reset,
                text_secondary: Color::Reset,
                text_dim: Color::Reset,
                text_muted: Color::Reset,
                accent: Color::Reset,
                accent_hover: Color::Reset,
                on_accent: Color::Reset,
                negative: Color::Reset,
                on_negative: Color::Reset,
                warning: Color::Reset,
                on_warning: Color::Reset,
            };
        }
        Self {
            no_color: false,
            bg: Color::Rgb(0x12, 0x12, 0x12),             // #121212 canvas & gutters
            panel: Color::Rgb(0x18, 0x18, 0x18),          // #181818 elevated card
            raised: Color::Rgb(0x24, 0x24, 0x24),         // #242424 selected row / keycap
            row_alt: Color::Rgb(0x15, 0x15, 0x15),        // #151515 subtle zebra
            border: Color::Rgb(0x28, 0x28, 0x28),         // #282828 inner gridlines / subtle frame
            border_strong: Color::Rgb(0x53, 0x53, 0x53),  // #535353 active frame / card top rule
            text_primary: Color::Rgb(0xFF, 0xFF, 0xFF),   // #FFFFFF
            text_secondary: Color::Rgb(0xB3, 0xB3, 0xB3), // #B3B3B3 (8.47:1 on #181818)
            text_dim: Color::Rgb(0x9A, 0x9A, 0x9A),       // #9A9A9A (6.31:1 on #181818)
            text_muted: Color::Rgb(0x72, 0x72, 0x72),     // #727272 non-text decor only
            accent: Color::Rgb(0x1D, 0xB9, 0x54),         // #1DB954 Obsidian Emerald
            accent_hover: Color::Rgb(0x1E, 0xD7, 0x60),   // #1ED760 terminal dot / focus
            on_accent: Color::Rgb(0x00, 0x00, 0x00),      // #000000
            negative: Color::Rgb(0xE2, 0x21, 0x34),       // #E22134 glyphs / badges / chart fills
            on_negative: Color::Rgb(0xFF, 0xFF, 0xFF),    // #FFFFFF (4.67:1 on #E22134)
            warning: Color::Rgb(0xE8, 0xB8, 0x4B),        // #E8B84B (9.63:1 on #181818)
            on_warning: Color::Rgb(0x12, 0x12, 0x12),     // #121212
        }
    }

    pub fn base(&self) -> Style {
        Style::default().bg(self.bg).fg(self.text_primary)
    }

    pub fn panel_block(&self) -> Style {
        Style::default().bg(self.panel).fg(self.text_primary)
    }

    pub fn border_style(&self, focused: bool) -> Style {
        Style::default().fg(if focused {
            self.border_strong
        } else {
            self.border
        })
    }

    /// Primary focal workspace frame with quiet `#1DB954` bar indicator (no solid green title block).
    pub fn panel_frame_widget<'a>(&self, title: &'a str, focused: bool) -> Block<'a> {
        let title_line = if focused {
            Line::from(vec![
                Span::styled(" ▎ ", self.positive()),
                Span::styled(format!("{title} "), self.header()),
            ])
        } else {
            Line::from(Span::styled(
                format!(" {title} "),
                Style::default()
                    .bg(self.panel)
                    .fg(self.text_secondary)
                    .add_modifier(Modifier::BOLD),
            ))
        };
        Block::default()
            .title(title_line)
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(self.border_style(focused))
            .padding(Padding::horizontal(1))
            .style(self.panel_block())
    }

    /// Borderless Obsidian Emerald elevated card with crisp top hairline rule only (kills double walls).
    pub fn panel_card_widget<'a>(&self, title: &'a str) -> Block<'a> {
        let title_line = Line::from(Span::styled(
            format!(" {title} "),
            Style::default()
                .bg(self.panel)
                .fg(self.text_secondary)
                .add_modifier(Modifier::BOLD),
        ));
        Block::default()
            .title(title_line)
            .borders(Borders::TOP)
            .border_style(Style::default().fg(self.border_strong))
            .padding(Padding::horizontal(1))
            .style(self.panel_block())
    }

    /// Compatibility delegate for primary framed panels.
    pub fn panel_block_widget<'a>(&self, title: &'a str, focused: bool) -> Block<'a> {
        self.panel_frame_widget(title, focused)
    }

    /// Full-width hairline section divider inside cards (replaces jagged raised sub-header bars).
    pub fn section_divider(&self, label: &str, width: usize) -> Line<'static> {
        let lbl = format!("{label} ");
        let used = lbl.chars().count();
        let rem = width.saturating_sub(used);
        Line::from(vec![
            Span::styled(lbl, self.muted().add_modifier(Modifier::BOLD)),
            Span::styled("─".repeat(rem), self.subtle_rule()),
        ])
    }

    pub fn header(&self) -> Style {
        Style::default()
            .fg(self.text_primary)
            .add_modifier(Modifier::BOLD)
    }

    pub fn table_header(&self) -> Style {
        if self.no_color {
            Style::default().add_modifier(Modifier::BOLD)
        } else {
            Style::default()
                .bg(self.panel)
                .fg(self.text_dim)
                .add_modifier(Modifier::BOLD)
        }
    }

    pub fn label(&self) -> Style {
        Style::default().fg(self.text_secondary)
    }

    /// WCAG AA passing secondary/metadata text (#9A9A9A on #181818 = 6.31:1).
    pub fn muted(&self) -> Style {
        Style::default().fg(self.text_dim)
    }

    /// Subtle non-text gridlines and inner dividers (#282828).
    pub fn subtle_rule(&self) -> Style {
        Style::default().fg(self.border)
    }

    /// Non-text gauge tracks and stronger structural dividers (#535353).
    pub fn track_style(&self) -> Style {
        Style::default().fg(self.border_strong)
    }

    pub fn positive(&self) -> Style {
        Style::default()
            .fg(self.accent)
            .add_modifier(Modifier::BOLD)
    }

    /// Strictly for non-text negative glyphs (`▼`, `━`, `▌`, candle bodies, SHAP bars).
    pub fn negative_glyph(&self) -> Style {
        Style::default().fg(self.negative)
    }

    /// AA-safe text style for negative numbers paired with a red `▼` glyph.
    pub fn negative_text(&self) -> Style {
        Style::default()
            .fg(self.text_primary)
            .add_modifier(Modifier::BOLD)
    }

    /// Non-text chart/bar negative style (do NOT use on body/table text over dark surfaces).
    pub fn negative(&self) -> Style {
        Style::default()
            .fg(self.negative)
            .add_modifier(Modifier::BOLD)
    }

    pub fn warning(&self) -> Style {
        Style::default()
            .fg(self.warning)
            .add_modifier(Modifier::BOLD)
    }

    pub fn keycap(&self) -> Style {
        if self.no_color {
            Style::default().add_modifier(Modifier::REVERSED)
        } else {
            Style::default()
                .bg(self.raised)
                .fg(self.text_primary)
                .add_modifier(Modifier::BOLD)
        }
    }

    pub fn brand_pill(&self) -> Style {
        if self.no_color {
            Style::default().add_modifier(Modifier::REVERSED | Modifier::BOLD)
        } else {
            Style::default()
                .bg(self.accent)
                .fg(self.on_accent)
                .add_modifier(Modifier::BOLD)
        }
    }

    /// Solid `#1DB954` pill reserved EXCLUSIVELY for the active navigation tab.
    pub fn tab_active(&self) -> Style {
        self.brand_pill()
    }

    pub fn tab_inactive(&self) -> Style {
        Style::default().fg(self.text_secondary)
    }

    pub fn row_selected(&self) -> Style {
        if self.no_color {
            Style::default().add_modifier(Modifier::REVERSED)
        } else {
            Style::default().bg(self.raised)
        }
    }

    pub fn row_even(&self) -> Style {
        Style::default().bg(self.panel)
    }

    pub fn row_odd(&self) -> Style {
        Style::default().bg(self.row_alt)
    }

    pub fn provenance_research(&self) -> Style {
        if self.no_color {
            Style::default().add_modifier(Modifier::REVERSED)
        } else {
            Style::default()
                .bg(self.warning)
                .fg(self.on_warning)
                .add_modifier(Modifier::BOLD)
        }
    }

    pub fn raised_block(&self) -> Style {
        Style::default().bg(self.raised).fg(self.text_primary)
    }

    pub fn badge_positive(&self) -> Style {
        if self.no_color {
            Style::default().add_modifier(Modifier::REVERSED | Modifier::BOLD)
        } else {
            Style::default()
                .bg(self.raised)
                .fg(self.accent)
                .add_modifier(Modifier::BOLD)
        }
    }

    pub fn badge_negative(&self) -> Style {
        if self.no_color {
            Style::default().add_modifier(Modifier::REVERSED | Modifier::BOLD)
        } else {
            Style::default()
                .bg(self.negative)
                .fg(self.on_negative)
                .add_modifier(Modifier::BOLD)
        }
    }

    pub fn badge_muted(&self) -> Style {
        if self.no_color {
            Style::default().add_modifier(Modifier::DIM)
        } else {
            Style::default().bg(self.raised).fg(self.text_secondary)
        }
    }

    /// Quiet `● ARMED` pill without solid green block clutter.
    pub fn armed_badge_spans(&self) -> Vec<Span<'static>> {
        if self.no_color {
            vec![Span::styled(" [ARMED] ", Style::default().add_modifier(Modifier::BOLD))]
        } else {
            vec![
                Span::styled(" ● ", Style::default().bg(self.raised).fg(self.accent)),
                Span::styled(
                    "ARMED ",
                    Style::default()
                        .bg(self.raised)
                        .fg(self.text_secondary)
                        .add_modifier(Modifier::BOLD),
                ),
            ]
        }
    }

    pub fn focus_field(&self, focused: bool) -> Style {
        if focused {
            if self.no_color {
                Style::default().add_modifier(Modifier::REVERSED | Modifier::BOLD)
            } else {
                Style::default()
                    .bg(self.raised)
                    .fg(self.accent_hover)
                    .add_modifier(Modifier::BOLD)
            }
        } else {
            Style::default().fg(self.text_primary)
        }
    }
}
