#!/usr/bin/env bash
# The start.sh opener and colours, white and silver: truecolour terminal art with MIA AI LAB.
# Prints on a terminal of 86+ columns; NO_COLOR (even empty), a log or a pipe gets the plain lines alone.
brand_style() {
  AE_INK= AE_QUIET= AE_WHITE= AE_SILVER= AE_RESET=
  if [[ -t 1 && ! ${NO_COLOR+x} && ${TERM:-} != dumb ]]; then
    AE_INK=$'\033[38;2;232;236;240m'
    AE_QUIET=$'\033[38;2;168;174;182m'
    AE_SILVER=$'\033[38;2;200;206;214m'
    AE_WHITE=$'\033[38;2;255;255;255m'
    AE_RESET=$'\033[0m'
  fi
}

_banner_wide() {
  printf '%s' "$AE_SILVER"
  printf '%s\n' '          :::::••*+•:                           ∙              
        :::::∙   :***+••:                 ::••+++**+++++•::    ███╗   ███╗██╗ █████╗ 
      :•::::∙ ∙   :#**++•••::         :•••••••••++****+++++•   ████╗ ████║██║██╔══██╗
    :•:::::::      +*++•:::••••:  :•++++•:::::•••••++++•••:    ██╔████╔██║██║███████║
   •••::::::::∙     *+•::∙∙∙∙:•++*****••:::::::••••++•:        ██║╚██╔╝██║██║██╔══██║
  •+•••::::::::::::∙•+::∙     ∙:•*+•:∙:+++++••••••+•:          ██║ ╚═╝ ██║██║██║  ██║
:+++++••••::::::::::•+:∙      :+*#•   ∙::•+**+••••:            ╚═╝     ╚═╝╚═╝╚═╝  ╚═╝
++++++++•••••••••++•:•:∙     ::+*+∙  ::∙∙:::+++•∙              
+*****++++++++++++:   •:    ∙::••∙  ::  ∙::::•+•                █████╗ ██╗  ██╗      █████╗ ██████╗ 
  •+*******+*++•      :•::   :::   •:     :::••+*+             ██╔══██╗██║  ██║     ██╔══██╗██╔══██╗
      ::••••:          ••::::::  ∙••∙::: ∙::::•••++•           ███████║██║  ██║     ███████║██████╔╝
                       :+••::∙  :•:     ∙:::::::•••++•:        ██╔══██║██║  ██║     ██╔══██║██╔══██╗
                        :*+•::∙::            ∙::::::••++•      ██║  ██║██║  ███████╗██║  ██║██████╔╝
                         :+••::                      ∙∙::      ╚═╝  ╚═╝╚═╝  ╚══════╝╚═╝  ╚═╝╚═════╝ 
                         ∙∙                                    
                 DeepSeek-V4.1-Flash-1214 on '"$count"' DGX Sparks (GB10, TP='"$ranks"')
               Engine by Andy Shu (blaesus/dsgx10) & Pico (pico-dgx-ds4)   '
  printf '%s' "$AE_RESET"
}

_banner_narrow() {
  printf '%s' "$AE_SILVER"
  printf '%s\n' '                                           ███╗   ███╗██╗ █████╗ 
      :::::•+•:              :::••:::      ████╗ ████║██║██╔══██╗
    ::::∙   +*++•::       :•:••++***++••   ██╔████╔██║██║███████║
   •:::::    *+•::•••:••++•::::•••++••:    ██║╚██╔╝██║██║██╔══██║
 :••::::::::∙••:∙   :+*+•:•••••••+•:       ██║ ╚═╝ ██║██║██║  ██║
•+++••:::::••••∙   ∙:**∙ ∙::+*+••:         ╚═╝     ╚═╝╚═╝╚═╝  ╚═╝
+***++••++++: ::   :••∙ :: :::++           
 :•++++++•:    •:∙ ::  •:  ∙:::++•          █████╗ ██╗  ██╗      █████╗ ██████╗ 
               :+•:∙  :: ∙∙::::••++•       ██╔══██╗██║  ██║     ██╔══██╗██╔══██╗
                :+•:::         ∙:::•••     ███████║██║  ██║     ███████║██████╔╝
                 ::∙                       ██╔══██║██║  ██║     ██╔══██║██╔══██╗
                                           ██║  ██║██║  ███████╗██║  ██║██████╔╝
        blaesus/dsgx10 + pico-dgx-ds4      ╚═╝  ╚═╝╚═╝  ╚══════╝╚═╝  ╚═╝╚═════╝ 
                                           
                 DeepSeek-V4.1-Flash-1214 on '"$count"' DGX Sparks (GB10, TP='"$ranks"')'
  printf '%s' "$AE_RESET"
}

banner() {
  local ranks="${TP_RANKS:-4}" count=four
  [[ "$ranks" != 3 ]] || count=three
  [[ "$ranks" != 8 ]] || count=eight
  brand_style
  if [[ -n $AE_RESET ]]; then
    local cols
    cols=$(tput cols 2>/dev/null || echo 120)
    if (( cols >= 108 )); then _banner_wide; elif (( cols >= 86 )); then _banner_narrow; fi
  fi
  local fab="${FABRIC_MODE:-switch}"
  local oea_lbl="${OEA:-off}"
  printf '%s%s%s\n' "$AE_WHITE" "${MODEL_NAME:-DeepSeek-V4.1-Flash-1214} (native FP8/FP4) | GB10 C++/CUDA + dsfront | by Mia's AI Lab" "$AE_RESET"
  printf '%s%s%s\n' "$AE_INK" "${ranks}x DGX Spark (sm_121a), TP=$ranks ($fab) | ${MAX_CTX:-1048576} ctx, ${SLOTS:-16} slots | OEA=${oea_lbl} | API :${PORT:-8888}" "$AE_RESET"
}
