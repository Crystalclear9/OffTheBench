// Native terminal settlement, hauling, lab reaction and downstream pickup in one shared world.
const path = require("path");
const readline = require("readline");
const inputs = path.resolve(process.argv[2]);
process.env.DRIVER_MODULE = path.join(inputs, "driver.cjs");
const load = file => require(path.join(inputs, file));
const C = load("constants");
const send = load("src/processor/intents/terminal/send");
const market = load("src/processor/global-intents/market");
const withdraw = load("src/processor/intents/creeps/withdraw");
const transfer = load("src/processor/intents/creeps/transfer");
const react = load("src/processor/intents/labs/run-reaction");
const grid = load("src/terminal-network").buildGrid(["E11S12","E12S12","E13S12","E14S12"], {x:11,y:11,width:4,height:3});
const supplies = ["primaryH","primaryO","reserveH","reserveO"];
const terminals = [];
const rooms = [];
const bulk = {
    update(obj, changes) {
        for (const [k,v] of Object.entries(changes)) {
            if (k === "store" || k === "storeCapacityResource") Object.assign(obj[k],v);
            else obj[k] = v;
        }
    },
    execute() { return Promise.resolve(); }
};
function object(id, type, room, x, y, capacity) {
    return {_id:id,type,room,user:id.startsWith("primary")||id.startsWith("reserve")?id:room,
            x,y,store:{},storeCapacity:capacity,effects:[],actionLog:{}};
}
for (const [i,id] of supplies.entries()) {
    const t=object(id,"terminal",`E${11+i}S11`,10,10,C.TERMINAL_CAPACITY);
    t.store={energy:1000,[id.slice(-1)]:300};
    t.cooldownTime=id.startsWith("primary")?Number(process.argv[3+i]||10):0;
    terminals.push(t);
}
for (let i=0;i<4;i++) {
    const room=`E${11+i}S13`;
    const dest=object("dest"+i,"terminal",room,10,10,C.TERMINAL_CAPACITY);
    terminals.push(dest);
    const objs={};
    function add(id,type,x,y,cap) {
        const obj=object(id,type,room,x,y,cap);
        objs[id]=obj;
        return obj;
    }
    objs[dest._id]=dest;
    const labs={}, porters={};
    for (const [j,m] of ["H","O"].entries()) {
        labs[m]=add(m,"lab",11,10+j,C.LAB_MINERAL_CAPACITY+C.LAB_ENERGY_CAPACITY);
        labs[m].storeCapacityResource={energy:C.LAB_ENERGY_CAPACITY};
        porters[m]=add("haul"+m,"creep",10,j?11:9,100);
    }
    const out=add("out","lab",12,11,C.LAB_MINERAL_CAPACITY+C.LAB_ENERGY_CAPACITY);
    out.storeCapacityResource={energy:C.LAB_ENERGY_CAPACITY};
    const client=add("user","creep",12,12,50);
    rooms.push({dest,objs,labs,porters,out,client});
}
async function step(msg) {
    const tick=msg.tick;
    const tx=[];
    for (const o of msg.orders) {
        const t=terminals[supplies.indexOf(o.actor)];
        if (!t || t.cooldownTime>tick || !rooms[o.root]) throw Error("illegal dispatch");
        send(t,{targetRoomName:rooms[o.root].dest.room,resourceType:o.actor.slice(-1),amount:100},{bulk,gameTime:tick});
    }
    // Room-local work sees only inventory from the preceding tick.
    for (const r of rooms) {
        const ctx={roomObjects:r.objs,bulk,eventLog:[],gameTime:tick};
        if (r.out.store.OH && !r.client.store.OH) withdraw(r.client,{id:"out",resourceType:"OH",amount:5},ctx);
        if (!r.out.store.OH && !r.client.store.OH) react(r.out,{lab1:"H",lab2:"O"},ctx);
        for (const m of ["H","O"]) {
            if (r.porters[m].store[m]) transfer(r.porters[m],{id:m,resourceType:m,amount:r.porters[m].store[m]},ctx);
            else if (r.dest.store[m]) withdraw(r.porters[m],{id:r.dest._id,resourceType:m,amount:100},ctx);
        }
    }
    const commit=market({orders:[],userIntents:[],usersById:{},gameTime:tick,terminalConnectivity:grid,
        roomObjectsByType:{terminal:terminals},bulkObjects:bulk,bulkUsers:bulk,bulkTransactions:{insert:r=>tx.push(r),execute:bulk.execute},
        bulkUsersMoney:bulk,bulkUsersResources:bulk,bulkMarketOrders:bulk,bulkMarketIntershardOrders:bulk});
    await commit();
    return {tx,cool:Object.fromEntries(terminals.slice(0,4).map(t=>[t._id,t.cooldownTime||0])),
        suppliers:terminals.slice(0,4).map(t=>({...t.store})),
        rooms:rooms.map(r=>({dest:r.dest.store,carried:[r.porters.H.store,r.porters.O.store],
            h:r.labs.H.store.H||0,o:r.labs.O.store.O||0,output:r.out.store.OH||0,got:r.client.store.OH||0}))};
}
(async()=>{
    for await(const line of readline.createInterface({input:process.stdin})){
        console.log(JSON.stringify(await step(JSON.parse(line))));
    }
})().catch(e=>{console.error(e);process.exitCode=1;});
