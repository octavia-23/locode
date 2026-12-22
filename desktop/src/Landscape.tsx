import { useEffect, useRef } from 'react'

// Pixel art is drawn at its native resolution so it stays crisp at different DPI settings.
const fox = [
  '        ##           ##        ',
  '        #o#         #o#        ',
  '        #ro##     ##or#        ',
  '        #rfoo#####oofr#        ',
  '        #rffoooooooffr#        ',
  '       #rooooyyyoooooor#       ',
  '       #oooyyyyyyyooooo#       ',
  '      #rooooooooooooooor#      ',
  '      #ooo##ooooooo##ooo#      ',
  '     #rfoo##ooooooo##oofr#     ',
  '      #fffoooofffoooofff#      ',
  '       #fffoof###foofff#       ',
  '        #fffffffffffff#        ',
  '  ###    ##ffffffffff#         ',
  ' #fff##  #rofffffffor#         ',
  '#fffffo##rooofffffooor#        ',
  '#fffooooroooofffffooorr#       ',
  '#ffooyoooooorfffffrooor#       ',
  ' #oooyyyoorrorfffrroorr#       ',
  ' #roooooor##rrooorrr###        ',
  '  ##rrrrr#ff#rrrrr#ff#         ',
  '    #################          ',
]
const palette: Record<string, string> = {
  '#': '#533529',
  o: '#f7792d',
  y: '#ffac48',
  r: '#cd5025',
  f: '#fff3d5',
}
const lightScene = {
  bg: '#fcfbf8',
  sun: '#ffdc9c',
  cloud1: '#f1e9dc',
  cloud2: '#f6ebdc',
  cloud3: '#f6efe5',
  backMountain: '#f6e4ca',
  frontMountain: '#e9d4b5',
  tree: '#baac8e',
  horizon: '#cbbb9e',
  pathOuter: '#e2d1b7',
  pathInner: '#b7997c',
  bush: '#91845f',
  star: '#ea9860',
  laptopBody: '#353036',
  laptopTop: '#98929a',
  laptopScreen: '#615e67',
  laptopGlow: '#fff6df',
  laptopBase: '#373139',
  laptopKey: '#89818a',
  shadow: '#dfcfb8',
}
const darkScene = {
  bg: '#0e0b09',
  sun: '#f4c77e',
  cloud1: '#241b16',
  cloud2: '#2d221c',
  cloud3: '#1e1612',
  backMountain: '#231914',
  frontMountain: '#19120e',
  tree: '#3d2f25',
  horizon: '#352820',
  pathOuter: '#2d211a',
  pathInner: '#563e30',
  bush: '#4b3b2c',
  star: '#f09f5c',
  laptopBody: '#1e1815',
  laptopTop: '#6b5b50',
  laptopScreen: '#3b302a',
  laptopGlow: '#ffe5a8',
  laptopBase: '#201916',
  laptopKey: '#635348',
  shadow: '#1e1612',
}
export default function Landscape({ dark = false }: { dark?: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const ctx = ref.current!.getContext('2d')!
    const s = dark ? darkScene : lightScene
    ctx.clearRect(0, 0, 146, 42)
    function rect(x: number, y: number, w: number, h: number, color: string) {
      ctx.fillStyle = color
      ctx.fillRect(x, y, w, h)
    }
    function cloud(x: number, y: number, c: string) {
      rect(x, y, 20, 1, c)
      rect(x + 3, y - 2, 13, 2, c)
      rect(x + 6, y - 4, 6, 2, c)
    }
    for (let i = -8; i <= 8; i++) {
      const w = Math.round(Math.sqrt(72 - i * i))
      rect(96 - w, 18 + i, 2 * w, 1, s.sun)
    }
    cloud(26, 21, s.cloud1)
    cloud(102, 16, s.cloud2)
    cloud(49, 9, s.cloud3)
    for (let x = 9; x < 137; x++) {
      const distance = Math.abs(x - 73)
      const back = Math.floor(28 + 3 * Math.cos(x / 6) + 2 * Math.sin(x / 3) + distance / 10)
      const front = Math.floor(32 + 2 * Math.sin(x / 7) + distance / 14)
      if (back < 37) rect(x, back, 1, 37 - back, s.backMountain)
      if (front < 38) rect(x, front, 1, 38 - front, s.frontMountain)
    }
    for (const [x, y] of [
      [37, 30],
      [42, 26],
      [48, 32],
      [110, 29],
      [115, 31],
      [122, 33],
    ]) {
      for (let i = 0; i < 3; i++) rect(x - i, y + 2 * i, 1 + i * 2, 3, s.tree)
      rect(x, y + 6, 1, 37 - y - 5, s.tree)
    }
    rect(18, 37, 110, 1, s.horizon)
    for (let step = 0; step < 7; step++) {
      rect(9 + step * 2, 28, 2, 11 - step, s.bg)
      rect(135 - step * 2, 28, 2, 11 - step, s.bg)
    }
    rect(41, 38, 66, 1, s.pathOuter)
    rect(55, 38, 39, 1, s.pathInner)
    for (const x of [29, 51, 99, 105, 119]) {
      rect(x, 35, 1, 2, s.bush)
      rect(x - 1, 34, 1, 2, s.bush)
      rect(x + 1, 35, 1, 1, s.bush)
    }
    for (const [x, y] of [
      [31, 34],
      [53, 19],
      [85, 7],
      [117, 24],
    ]) {
      rect(x, y - 1, 1, 3, s.star)
      rect(x - 1, y, 3, 1, s.star)
    }
    fox.forEach((row, y) =>
      [...row].forEach((pixel, x) => {
        if (palette[pixel]) rect(56 + x, 16 + y, 1, 1, palette[pixel])
      }),
    )
    // Angled laptop lid and base
    for (let i = 0; i < 10; i++) {
      const left = 76 - Math.floor(i / 3)
      rect(left, 27 + i, 16, 1, s.laptopBody)
      if (i > 0 && i < 9) rect(left + 1, 27 + i, 14, 1, i === 1 ? s.laptopTop : s.laptopScreen)
    }
    rect(80, 31, 2, 2, s.laptopGlow)
    rect(68, 36, 21, 2, s.laptopBase)
    rect(69, 36, 17, 1, s.laptopKey)
    rect(60, 40, 6, 1, s.shadow)
    rect(90, 40, 3, 1, s.shadow)
  }, [dark])
  return <canvas className="landscape" width={146} height={42} ref={ref} aria-hidden="true" />
}
