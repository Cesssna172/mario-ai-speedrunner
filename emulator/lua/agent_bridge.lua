-- One blocking request per decision. Never advance an idle agent.
comm.socketServerSetTimeout(43200000)
client.setscreenshotosd(false)
client.frameskip(0)
local function advance(action,n)
    local pad={}
    for _,k in ipairs({"Left","Right","A","B","Up","Down","Start","Select"}) do
        pad["P1 "..k] = action:find(" "..k.." ",1,true) ~= nil
    end
    for j=1,n do
        joypad.set(pad)
        emu.frameadvance()
    end
end
local _,core=pcall(function() return client.getconfig().PreferredCores["NES"] end)
comm.socketServerSend(table.concat({emu.getsystemid(),tostring(core),emu.getdisplaytype(),
    tostring(gameinfo.getstatus()),tostring(gameinfo.isstatusbad()),gameinfo.getromhash(),
    tostring(emu.getboardname()),tostring(gameinfo.indatabase())},"|"))
local speed=tonumber(comm.socketServerResponse())
if not speed then client.exit() return end
emu.limitframerate(false)
-- Only the title menu is automated. The agent starts at the entrance to 1-1.
advance("",150)
advance(" Start ",2)
advance("",198)
local initial=memorysavestate.savecorestate()
if speed>0 then client.speedmode(speed) emu.limitframerate(true) end
while true do
    comm.socketServerSend(tostring(emu.framecount()))
    local cmd=comm.socketServerScreenShotResponse()
    if not cmd or cmd=="quit" or cmd=="" then break end
    if cmd=="reset" then
        memorysavestate.loadcorestate(initial)
        advance("",1)
    elseif cmd:sub(1,7)=="verify " then
        -- Batched verification of a recorded controller trace, no savestate.
        for n,buttons in cmd:sub(8):gmatch("(%d+):([^;]+);") do
            advance(" "..buttons.." ",tonumber(n))
        end
    elseif cmd:sub(1,5)=="save " then
        savestate.save(cmd:sub(6),true)
    elseif cmd:sub(1,5)=="load " then
        savestate.load(cmd:sub(6),true)
    else
        local n,buttons=cmd:match("^(%d+) (.+)$")
        if not n then break end
        advance(" "..buttons.." ",tonumber(n))
    end
end
client.exit()
