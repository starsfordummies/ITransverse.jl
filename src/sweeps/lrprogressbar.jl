@enum BarStyle KnightRider Heatmap

# ANSI 256-colour helpers (foreground \e[38;5;<n>m)
const _ANSI_BLUE   = "\e[38;5;27m"   # bright blue   — <1 s
const _ANSI_CYAN   = "\e[38;5;45m"   # cyan          — 1–3 s
const _ANSI_GREEN  = "\e[38;5;46m"   # bright green  — 3–10 s
const _ANSI_YELLOW = "\e[38;5;226m"  # yellow        — 10–60 s
const _ANSI_ORANGE = "\e[38;5;208m"  # orange        — 1–10 min
const _ANSI_RED    = "\e[38;5;196m"  # bright red    — >10 min
const _ANSI_RESET  = "\e[0m"

function _time_color(dt::Real)
    dt <  1.0  && return _ANSI_BLUE
    dt <  3.0  && return _ANSI_CYAN
    dt < 10.0  && return _ANSI_GREEN
    dt < 60.0  && return _ANSI_YELLOW
    dt < 600.0 && return _ANSI_ORANGE
    return _ANSI_RED
end

mutable struct LRProgressBar
    style::BarStyle
    width::Int
    trail::Int                  # KnightRider only
    color::String               # KnightRider only
    active::Bool
    showvalues::Vector{Pair}
    _nlines::Int
    # Heatmap state
    _total::Int                 # total sites for the current sweep
    _cells_l::Vector{String}    # L→R row: filled left to right
    _cells_r::Vector{String}    # R→L row: filled right to left
    _t_start::Float64           # time of last update_pbar! call (to measure dt)
end

_stdout_isatty() = stdout isa Base.TTY

# ── global cleanup on exit / ^C ───────────────────────────────────────────────

# Holds a reference to the currently active bar (if any) so atexit can clean it up.
const _current_bar = Ref{Union{LRProgressBar, Nothing}}(nothing)
const _atexit_registered = Ref(false)

function _register_atexit!()
    _atexit_registered[] && return
    _atexit_registered[] = true
    atexit() do
        b = _current_bar[]
        b === nothing && return
        b.active || return
        # Best-effort: move to a clean line and restore cursor.
        # We may be mid-line, so: carriage-return, clear to end of screen, show cursor.
        try
            b._nlines > 1 && print("\e[$(b._nlines - 1)A")
            print("\r\e[J\e[?25h")
            flush(stdout)
        catch
        end
    end
end

"""
    LRProgressBar(; style=KnightRider, width=40, trail=6, color="\e[32m")

- `style = KnightRider` — the classic bouncing-dot animation (original behaviour).
- `style = Heatmap`     — fills the bar left-to-right; each cell is coloured by
  the time spent on that site: green (<1 s), yellow (1–5 s), red (≥5 s).
"""
function LRProgressBar(; active::Bool=_stdout_isatty(), style::BarStyle=KnightRider, width=40, trail=6, color=_ANSI_GREEN)
    if active
        _register_atexit!()
        print("\e[?25l")  # hide cursor
    end
    b = LRProgressBar(style, width, trail, color, active, Pair[], 0, 0,
                      fill(" ", width), fill(" ", width), time())
    _current_bar[] = b
    b
end

"""
    restore_terminal()

Restore cursor visibility and reset colours. Call this manually after a `^C`
interrupted a bare (non-do-block) `LRProgressBar` and left the terminal broken.
"""
restore_terminal() = (print("\e[?25h", _ANSI_RESET); flush(stdout))

# ── internal rendering ────────────────────────────────────────────────────────

function _clear_previous!(b::LRProgressBar)
    b._nlines == 0 && return
    b._nlines > 1 && print("\e[$(b._nlines - 1)A")
    print("\r\e[J")
end

function _print_info_line!(b::LRProgressBar)
    isempty(b.showvalues) && return 0
    info = join(["$(k) = $(v)" for (k, v) in b.showvalues], "  |  ")
    print("\n  ", info, "\e[K")
    return 1
end

function _render_knightrider!(b::LRProgressBar, pos::Int, total::Int)
    scaled = round(Int, 1 + (pos - 1) * (b.width - 1) / max(total - 1, 1))
    bar = fill(' ', b.width)
    for t in 0:b.trail-1
        p = scaled - t
        1 <= p <= b.width || continue
        bar[p] = t == 0 ? '█' : t < b.trail÷2 ? '▓' : t < b.trail-1 ? '▒' : '░'
    end
    print(b.color, "[", join(bar), "]", _ANSI_RESET, " site ", pos, "/", total, "\e[K")
    b._nlines = 1 + _print_info_line!(b)
    flush(stdout)
end

function _render_heatmap!(b::LRProgressBar, pos::Int, total::Int, dir::Symbol)
    cell = round(Int, 1 + (pos - 1) * (b.width - 1) / max(total - 1, 1))
    dt   = time() - b._t_start
    blk  = _time_color(dt) * "█" * _ANSI_RESET

    if dir == :left
        b._cells_l[cell] = blk
    else
        b._cells_r[cell] = blk
    end

    bar_l = "[" * join(b._cells_l) * "] →\e[K"
    bar_r = "\n[" * join(b._cells_r) * "] ←\e[K"
    print(bar_l, bar_r)
    b._nlines = 2 + _print_info_line!(b)
    flush(stdout)
end

# ── public API ────────────────────────────────────────────────────────────────

"""
    update_pbar!(b, pos, total; dir=:left, showvalues=[...])

Redraw the bar at `pos`/`total`.

- `dir` (Heatmap only): `:left` for L→R sweep (top row fills left to right),
  `:right` for R→L sweep (bottom row fills right to left).
- `showvalues`: optional `key => value` pairs shown below the bar.
  If omitted, the previously stored values are kept.

The elapsed time since the previous `update_pbar!` call colours the current cell,
so call once per site immediately after the work for that site completes.
"""
function update_pbar!(b::LRProgressBar, pos::Int, total::Int; dir::Symbol=:left, showvalues=nothing)
    b.active || return
    showvalues !== nothing && (b.showvalues = collect(Pair, showvalues))
    if b.style == Heatmap && b._total != total
        # New sweep pair: reset both rows
        b._total  = total
        b._cells_l = fill(" ", b.width)
        b._cells_r = fill(" ", b.width)
    end
    _clear_previous!(b)
    if b.style == KnightRider
        _render_knightrider!(b, pos, total)
    else
        _render_heatmap!(b, pos, total, dir)
    end
    b._t_start = time()
end

"""
    set_info!(b; showvalues=[...])

Update the displayed key-value lines without changing the bar position.
Call this at any point to refresh the info section.
"""
function set_info!(b::LRProgressBar; showvalues)
    b.active || return
    b.showvalues = collect(Pair, showvalues)
end

"""Update key `k` in a showvalues vector in-place, or append if not present."""
function svset!(sv::Vector{<:Pair}, k, v)
    i = findfirst(p -> first(p) == k, sv)
    i === nothing ? push!(sv, k => v) : (sv[i] = k => v)
    sv
end

function close!(b::LRProgressBar)
    b.active || return
    b._nlines > 1 && print("\e[$(b._nlines - 1)A")
    print("\r\e[J")   # clear bar + value lines
    print("\e[?25h")  # restore cursor
    flush(stdout)
    b.active = false
    _current_bar[] === b && (_current_bar[] = nothing)
end
