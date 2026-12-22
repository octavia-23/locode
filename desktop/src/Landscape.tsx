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
export default function Landscape() {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const ctx = ref.current!.getContext('2d')!
    function rect(x: number, y: number, w: number, h: number, color: string) {
      ctx.fillStyle = color
      ctx.fillRect(x, y, w, h)
    }
    function cloud(x: number, y: number, c: string) {
      rect(x, y, 20, 1, c)
      rect(x + 3, y - 2, 13, 2, c)
      rect(x + 6, y - 4, 6, 2, c)
    }
    const sun = '#ffdc9c'
    for (let i = -8; i <= 8; i++) {
      const w = Math.round(Math.sqrt(72 - i * i))
      rect(96 - w, 18 + i, 2 * w, 1, sun)
    }
    cloud(26, 21, '#f1e9dc')
    cloud(102, 16, '#f6ebdc')
    cloud(49, 9, '#f6efe5')
    for (let x = 9; x < 137; x++) {
      const distance = Math.abs(x - 73)
      const back = Math.floor(28 + 3 * Math.cos(x / 6) + 2 * Math.sin(x / 3) + distance / 10)
      const front = Math.floor(32 + 2 * Math.sin(x / 7) + distance / 14)
      if (back < 37) rect(x, back, 1, 37 - back, '#f6e4ca')
      if (front < 38) rect(x, front, 1, 38 - front, '#e9d4b5')
    }
    for (const [x, y] of [
      [37, 30],
      [42, 26],
      [48, 32],
      [110, 29],
      [115, 31],
      [122, 33],
    ]) {
      for (let i = 0; i < 3; i++) rect(x - i, y + 2 * i, 1 + i * 2, 3, '#baac8e')
      rect(x, y + 6, 1, 37 - y - 5, '#baac8e')
    }
    rect(18, 37, 110, 1, '#cbbb9e')
    for (let step = 0; step < 7; step++) {
      rect(9 + step * 2, 28, 2, 11 - step, '#fcfbf8')
      rect(135 - step * 2, 28, 2, 11 - step, '#fcfbf8')
    }
    rect(41, 38, 66, 1, '#e2d1b7')
    rect(55, 38, 39, 1, '#b7997c')
    for (const x of [29, 51, 99, 105, 119]) {
      rect(x, 35, 1, 2, '#91845f')
      rect(x - 1, 34, 1, 2, '#91845f')
      rect(x + 1, 35, 1, 1, '#91845f')
    }
    for (const [x, y] of [
      [31, 34],
      [53, 19],
      [85, 7],
      [117, 24],
    ]) {
      rect(x, y - 1, 1, 3, '#ea9860')
      rect(x - 1, y, 3, 1, '#ea9860')
    }
    fox.forEach((row, y) =>
      [...row].forEach((pixel, x) => {
        if (palette[pixel]) rect(56 + x, 16 + y, 1, 1, palette[pixel])
      }),
    )
    // Angled laptop lid and base
    for (let i = 0; i < 10; i++) {
      const left = 76 - Math.floor(i / 3)
      rect(left, 27 + i, 16, 1, '#353036')
      if (i > 0 && i < 9) rect(left + 1, 27 + i, 14, 1, i === 1 ? '#98929a' : '#615e67')
    }
    rect(80, 31, 2, 2, '#fff6df')
    rect(68, 36, 21, 2, '#373139')
    rect(69, 36, 17, 1, '#89818a')
    rect(60, 40, 6, 1, '#dfcfb8')
    rect(90, 40, 3, 1, '#dfcfb8')
  }, [])
  return <canvas className="landscape" width={146} height={42} ref={ref} aria-hidden="true" />
}
