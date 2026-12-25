#![forbid(unsafe_code)]

use rune::Color;

fn hex(s: &str) -> Color {
    rune::color::hex(s).unwrap_or(Color::WHITE)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ThemeId {
    #[default]
    ObsidianWalnut,
    PorcelainClub,
    NordicSlate,
    MatchaPaper,
    MidnightVelvet,
}

impl ThemeId {
    pub const ALL: [ThemeId; 5] = [
        ThemeId::ObsidianWalnut,
        ThemeId::PorcelainClub,
        ThemeId::NordicSlate,
        ThemeId::MatchaPaper,
        ThemeId::MidnightVelvet,
    ];

    pub fn id(self) -> &'static str {
        match self {
            ThemeId::ObsidianWalnut => "obsidian-walnut",
            ThemeId::PorcelainClub => "porcelain-club",
            ThemeId::NordicSlate => "nordic-slate",
            ThemeId::MatchaPaper => "matcha-paper",
            ThemeId::MidnightVelvet => "midnight-velvet",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            ThemeId::ObsidianWalnut => "Obsidian Walnut",
            ThemeId::PorcelainClub => "Porcelain Club",
            ThemeId::NordicSlate => "Nordic Slate",
            ThemeId::MatchaPaper => "Matcha Paper",
            ThemeId::MidnightVelvet => "Midnight Velvet",
        }
    }

    pub fn short_name(self) -> &'static str {
        match self {
            ThemeId::ObsidianWalnut => "Walnut",
            ThemeId::PorcelainClub => "Porcelain",
            ThemeId::NordicSlate => "Nordic",
            ThemeId::MatchaPaper => "Matcha",
            ThemeId::MidnightVelvet => "Velvet",
        }
    }

    pub fn is_light(self) -> bool {
        matches!(self, ThemeId::PorcelainClub | ThemeId::MatchaPaper)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Theme {
    pub id: ThemeId,
    pub bg: Color,
    pub surface: Color,
    pub surface_raised: Color,
    pub surface_subtle: Color,
    pub border: Color,
    pub border_strong: Color,

    pub text_primary: Color,
    pub text_secondary: Color,
    pub text_muted: Color,
    pub on_accent: Color,

    pub accent: Color,
    pub accent_soft: Color,
    pub success: Color,
    pub warning: Color,
    pub danger: Color,
    pub info: Color,

    pub board_bezel: Color,
    pub sq_light: Color,
    pub sq_dark: Color,
    pub sq_last_light: Color,
    pub sq_last_dark: Color,
    pub sq_selected: Color,
    pub coord_on_light: Color,
    pub coord_on_dark: Color,
    pub legal_dot: Color,

    pub piece_white_fill: Color,
    pub piece_white_stroke: Color,
    pub piece_white_detail: Color,
    pub piece_black_fill: Color,
    pub piece_black_stroke: Color,
    pub piece_black_detail: Color,

    pub eval_white: Color,
    pub eval_black: Color,
    pub eval_graph_fill: Color,
    pub eval_graph_line: Color,
}

pub fn theme(id: ThemeId) -> Theme {
    match id {
        ThemeId::ObsidianWalnut => {
            let accent = hex("#D9A85B");
            Theme {
                id,
                bg: hex("#11100F"),
                surface: hex("#191715"),
                surface_raised: hex("#23201D"),
                surface_subtle: hex("#151311"),
                border: hex("#2D2823"),
                border_strong: hex("#3E3730"),
                text_primary: hex("#F4EFE6"),
                text_secondary: hex("#D4CBC0"),
                text_muted: hex("#9C9388"),
                on_accent: hex("#14110D"),
                accent,
                accent_soft: accent.alpha(0.16),
                success: hex("#34D399"),
                warning: hex("#F59E0B"),
                danger: hex("#EF4444"),
                info: hex("#38BDF8"),
                board_bezel: hex("#28211B"),
                sq_light: hex("#EADEC9"),
                sq_dark: hex("#8A6546"),
                sq_last_light: hex("#E5CF87"),
                sq_last_dark: hex("#A78A42"),
                sq_selected: hex("#5B8EC9"),
                coord_on_light: hex("#6E4F35"),
                coord_on_dark: hex("#E6D8C2"),
                legal_dot: hex("#D9A85B"),
                piece_white_fill: hex("#FAF4E8"),
                piece_white_stroke: hex("#241C16"),
                piece_white_detail: hex("#40342A"),
                piece_black_fill: hex("#211C19"),
                piece_black_stroke: hex("#F0E6D4"),
                piece_black_detail: hex("#CFC1AA"),
                eval_white: hex("#F3ECE0"),
                eval_black: hex("#2A2520"),
                eval_graph_fill: accent.alpha(0.24),
                eval_graph_line: accent,
            }
        }
        ThemeId::PorcelainClub => {
            let accent = hex("#C4552D");
            Theme {
                id,
                bg: hex("#F5F2EB"),
                surface: hex("#FFFFFF"),
                surface_raised: hex("#EFECE4"),
                surface_subtle: hex("#FAF8F4"),
                border: hex("#DDD6C8"),
                border_strong: hex("#C9C0AE"),
                text_primary: hex("#1F1D1A"),
                text_secondary: hex("#423D36"),
                text_muted: hex("#6A6359"),
                on_accent: hex("#FFFDF9"),
                accent,
                accent_soft: accent.alpha(0.12),
                success: hex("#1D7A4E"),
                warning: hex("#B76E00"),
                danger: hex("#C6362F"),
                info: hex("#1D6FA5"),
                board_bezel: hex("#CFC6B6"),
                sq_light: hex("#EEEBD9"),
                sq_dark: hex("#769656"),
                sq_last_light: hex("#F3E7A1"),
                sq_last_dark: hex("#B5BE59"),
                sq_selected: hex("#5E8EC4"),
                coord_on_light: hex("#586F3F"),
                coord_on_dark: hex("#EEEBD9"),
                legal_dot: accent,
                piece_white_fill: hex("#FCF9F2"),
                piece_white_stroke: hex("#24201C"),
                piece_white_detail: hex("#494139"),
                piece_black_fill: hex("#262421"),
                piece_black_stroke: hex("#EFEAE0"),
                piece_black_detail: hex("#CFC7B8"),
                eval_white: hex("#FCFBF8"),
                eval_black: hex("#2B2823"),
                eval_graph_fill: accent.alpha(0.20),
                eval_graph_line: accent,
            }
        }
        ThemeId::NordicSlate => {
            let accent = hex("#38D9A9");
            Theme {
                id,
                bg: hex("#0D1218"),
                surface: hex("#141C25"),
                surface_raised: hex("#1D2835"),
                surface_subtle: hex("#101720"),
                border: hex("#233040"),
                border_strong: hex("#314256"),
                text_primary: hex("#EDF2F7"),
                text_secondary: hex("#C5D1DF"),
                text_muted: hex("#8B9BB0"),
                on_accent: hex("#091614"),
                accent,
                accent_soft: accent.alpha(0.15),
                success: hex("#34D399"),
                warning: hex("#FBBF24"),
                danger: hex("#F87171"),
                info: hex("#60A5FA"),
                board_bezel: hex("#1C2734"),
                sq_light: hex("#DCE4EE"),
                sq_dark: hex("#5C7694"),
                sq_last_light: hex("#B9D7F5"),
                sq_last_dark: hex("#6F95BA"),
                sq_selected: hex("#38D9A9").alpha(0.75),
                coord_on_light: hex("#465D78"),
                coord_on_dark: hex("#DCE4EE"),
                legal_dot: accent,
                piece_white_fill: hex("#F4F7FB"),
                piece_white_stroke: hex("#16202C"),
                piece_white_detail: hex("#334457"),
                piece_black_fill: hex("#1A222D"),
                piece_black_stroke: hex("#E2EAF4"),
                piece_black_detail: hex("#B8C7D9"),
                eval_white: hex("#ECF2F8"),
                eval_black: hex("#1F2A38"),
                eval_graph_fill: accent.alpha(0.22),
                eval_graph_line: accent,
            }
        }
        ThemeId::MatchaPaper => {
            let accent = hex("#2D6A4F");
            Theme {
                id,
                bg: hex("#F4F2EA"),
                surface: hex("#FCFBF7"),
                surface_raised: hex("#EAE6DA"),
                surface_subtle: hex("#F0EDE3"),
                border: hex("#D6D0C0"),
                border_strong: hex("#C2BBA8"),
                text_primary: hex("#1F241E"),
                text_secondary: hex("#3E473C"),
                text_muted: hex("#626C5F"),
                on_accent: hex("#F7FAF7"),
                accent,
                accent_soft: accent.alpha(0.12),
                success: hex("#2D6A4F"),
                warning: hex("#B4690E"),
                danger: hex("#BD3832"),
                info: hex("#26678E"),
                board_bezel: hex("#CBC4B1"),
                sq_light: hex("#E9E4D3"),
                sq_dark: hex("#6F8766"),
                sq_last_light: hex("#DFE19C"),
                sq_last_dark: hex("#9CB168"),
                sq_selected: hex("#4B8B70"),
                coord_on_light: hex("#4C6045"),
                coord_on_dark: hex("#E9E4D3"),
                legal_dot: accent,
                piece_white_fill: hex("#FAF8F0"),
                piece_white_stroke: hex("#1E241C"),
                piece_white_detail: hex("#3F493C"),
                piece_black_fill: hex("#232921"),
                piece_black_stroke: hex("#EDEAE0"),
                piece_black_detail: hex("#C9C5B5"),
                eval_white: hex("#F9F7F1"),
                eval_black: hex("#242B22"),
                eval_graph_fill: accent.alpha(0.20),
                eval_graph_line: accent,
            }
        }
        ThemeId::MidnightVelvet => {
            let accent = hex("#F0A53B");
            Theme {
                id,
                bg: hex("#0B0C0F"),
                surface: hex("#14161C"),
                surface_raised: hex("#1D2029"),
                surface_subtle: hex("#101217"),
                border: hex("#262A36"),
                border_strong: hex("#363B4B"),
                text_primary: hex("#F2F4F8"),
                text_secondary: hex("#C8CEDB"),
                text_muted: hex("#8E95A8"),
                on_accent: hex("#15110A"),
                accent,
                accent_soft: accent.alpha(0.16),
                success: hex("#34D399"),
                warning: hex("#F0A53B"),
                danger: hex("#F87171"),
                info: hex("#60A5FA"),
                board_bezel: hex("#1E212B"),
                sq_light: hex("#D7DBE2"),
                sq_dark: hex("#565E70"),
                sq_last_light: hex("#E8CF8E"),
                sq_last_dark: hex("#9A8955"),
                sq_selected: hex("#4F86D8"),
                coord_on_light: hex("#424958"),
                coord_on_dark: hex("#D7DBE2"),
                legal_dot: accent,
                piece_white_fill: hex("#F3F5F8"),
                piece_white_stroke: hex("#181A22"),
                piece_white_detail: hex("#3A3F4D"),
                piece_black_fill: hex("#1E212B"),
                piece_black_stroke: hex("#E5E8EE"),
                piece_black_detail: hex("#BAC1CF"),
                eval_white: hex("#ECEEF3"),
                eval_black: hex("#222530"),
                eval_graph_fill: accent.alpha(0.24),
                eval_graph_line: accent,
            }
        }
    }
}
