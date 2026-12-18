-- Diagnostic only; training loop and termination detection are not implemented.
comm.socketServerSetTimeout(30000)
while true do
    local command = comm.socketServerScreenShotResponse()
    if command == nil or command == 'quit' then break end
    local buttons = {}
    if command == 'right' then buttons['P1 Right'] = true end
    if command == 'start' then buttons['P1 Start'] = true end
    joypad.set(buttons)
    emu.frameadvance()
end
